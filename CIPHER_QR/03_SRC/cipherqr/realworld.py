"""Track C (v1.4) — real-world evaluation suite on the LARGEST public phishing corpus (PhreshPhish, 498k train / 168k test).

Why a URL-level track in a quishing paper: Track A shows that the transferable evidence of a QR code is its decoded payload
(visual evidence adds ΔAUC ≈ 0.0003). Track C therefore stress-tests the payload branch of the decision engine on real,
large, time-stamped data, and asks the deployment questions that synthetic QR corpora cannot answer:

  N15  Base-rate-faithful decisions — the official PhreshPhish benchmarks (base rates 0.05 % … 5 %) + label-shift-weighted
       conformal risk control (CRC calibrated at the deployment prevalence instead of the ~45 % training prevalence).
  N16  Temporal decay with a label-free drift alarm — monthly AUC on the temporal test split vs a KS drift statistic of the
       score distribution (no labels needed at deployment).
  N17  Leave-brand-out generalisation — phishing pages that impersonate brands never seen in training.
  N18  Cross-source label-consistency audit — the same canonical URL labelled differently by two public corpora
       (implemented in datacontracts.py; consumed here only for reporting).
  OC   Over-fitting control — domain-disjoint validation, early stopping, learning curves with generalisation gap,
       label-permutation sanity check, optimism (validation → internal test → temporal test).

Every number written here comes from executed code; nothing is hard-coded. Payloads are never resolved.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as SKM

from . import leakage
from . import selective as SEL
from .experiments import save_json

BASE_RATES = {"benchmark-005": 0.0005, "benchmark-010": 0.001, "benchmark-050": 0.005, "benchmark-100": 0.01, "benchmark-500": 0.05}


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """CSV always (diff-able, opens anywhere) + Parquet when pyarrow is present."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    return path.with_suffix(".csv")


def auc(y, p):
    y = np.asarray(y)
    return float(SKM.roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def ap(y, p):
    y = np.asarray(y)
    return float(SKM.average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def boot_ci(values, n_iter=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the MEAN over independent units (e.g. the official benchmarks of one base rate)."""
    v = np.asarray([x for x in values if x == x], float)
    if len(v) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (n_iter, len(v)), replace=True).mean(1) if len(v) > 1 else np.repeat(v.mean(), 2)
    return {"mean": float(v.mean()), "lo": float(np.quantile(m, alpha / 2)), "hi": float(np.quantile(m, 1 - alpha / 2)), "n": int(len(v))}


def _clean(df):
    d = df[df.harmonized_label.isin([0, 1]) & df.payload.notna() & df.payload_type.eq("URL")].copy()
    d = d[d.payload.str.len() <= 2000]
    return d.reset_index(drop=True)


class HashedCharLR:
    """Char 1–5-gram hashing (2^22 dims, no vocabulary to overfit/leak) + L2 logistic regression trained by SGD.
    Scales to millions of URLs on CPU; alpha (L2 strength) is selected on the DOMAIN-DISJOINT validation split only."""

    def __init__(self, alpha=1e-5, n_features=2 ** 22, seed=42, epochs=8):
        self.alpha, self.n_features, self.seed, self.epochs = alpha, n_features, seed, epochs

    def _vec(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        return HashingVectorizer(analyzer="char", ngram_range=(1, 5), n_features=self.n_features, alternate_sign=False,
                                 norm="l2", lowercase=False, dtype=np.float32)

    def transform(self, urls):
        return self._vec().transform([u if isinstance(u, str) else "" for u in urls])

    def fit(self, urls, y, X=None):
        from sklearn.linear_model import SGDClassifier
        X = self.transform(urls) if X is None else X
        self.clf = SGDClassifier(loss="log_loss", alpha=self.alpha, max_iter=self.epochs, tol=None, random_state=self.seed,
                                 class_weight="balanced")
        self.clf.fit(X, np.asarray(y).astype(int))
        return self

    def predict_proba(self, urls=None, X=None):
        X = self.transform(urls) if X is None else X
        return self.clf.predict_proba(X)[:, 1]


def select_alpha(Xtr, ytr, Xva, yva, grid=(1e-7, 1e-6, 1e-5, 1e-4), seed=42):
    rows = []
    for a in grid:
        m = HashedCharLR(alpha=a, seed=seed).fit(None, ytr, X=Xtr)
        rows.append({"alpha": a, "train_auc": auc(ytr, m.predict_proba(X=Xtr)), "val_auc": auc(yva, m.predict_proba(X=Xva))})
    df = pd.DataFrame(rows)
    df["gap"] = df.train_auc - df.val_auc
    best = float(df.sort_values(["val_auc", "alpha"], ascending=[False, False]).iloc[0].alpha)
    return best, df


def lexical_hgb(Ltr, ytr, Lva, yva, seed=42):
    """34 hand-crafted lexical features + histogram gradient boosting with early stopping on an internal 10 % split."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
                                       early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed)
    m.fit(Ltr, np.asarray(ytr).astype(int))
    return m


def train_char_cnn(chars, y, idx_tr, idx_va, seed, epochs, device, bs, log=None):
    """GPU CharCNN with early stopping on validation NLL (patience 2), AdamW + cosine LR, grad clipping (models.train_torch)."""
    from .models import CharCNN, Head, predict_torch, train_torch
    from .config import set_seed
    set_seed(seed)
    net = Head(CharCNN())
    pos = float(np.mean(y[idx_tr]))
    net, hist = train_torch(net, chars[idx_tr], y[idx_tr], chars[idx_va], y[idx_va], epochs=epochs, bs=bs, lr=2e-3, device=device,
                            seed=seed, pos_weight=(1 - pos) / max(pos, 1e-6), patience=2, log=log)
    return net, hist, (lambda X: predict_torch(net, X, bs=2048, device=device))


def fusion_weights(probs_val, y_val):
    """Convex weights (softmax-parametrised) minimising validation NLL of the weighted probability average.
    Torch-free (works on CPU-only installs); weights are fitted on VALIDATION only."""
    from scipy.optimize import minimize
    P = np.clip(np.vstack(probs_val).T.astype(float), 1e-6, 1 - 1e-6)
    y = np.asarray(y_val, float)

    def nll(a):
        w = np.exp(a - a.max())
        w /= w.sum()
        p = np.clip(P @ w, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    a = minimize(nll, np.zeros(P.shape[1]), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-7}).x
    w = np.exp(a - a.max())
    return w / w.sum()


def load_benchmarks(raw_dir: Path) -> dict:
    """Reads benchmark/benign.txt, phish.txt and benchmark-XXX/*.txt (sha256 ids) downloaded by acquisition (D02)."""
    files = sorted(Path(raw_dir).rglob("benchmark/benign.txt"))
    if not files:
        return {}
    b = files[-1].parent
    rd = lambda p: set(p.read_text(encoding="utf-8").split())
    out = {"benign": rd(b / "benign.txt"), "full": rd(b / "phish.txt") if (b / "phish.txt").exists() else set(), "sets": {}}
    for folder, rate in BASE_RATES.items():
        fs = sorted((b / folder).glob("*.txt"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
        out["sets"][folder] = {"rate": rate, "files": [rd(f) for f in fs]}
    return out


def decision_metrics(y, p, t_allow, t_block):
    y = np.asarray(y).astype(int)
    allow, block = p < t_allow, p >= t_block
    n, n_ben, n_ph = len(y), int((y == 0).sum()), int((y == 1).sum())
    return {"coverage": float((allow | block).mean()), "missed_phish_per_scan": float((allow & (y == 1)).mean()),
            "false_block_per_scan": float((block & (y == 0)).mean()),
            "phish_share_among_allow": float(y[allow].mean()) if allow.any() else float("nan"),
            "precision_block": float(y[block].mean()) if block.any() else float("nan"),
            "recall_block": float((block & (y == 1)).sum() / max(n_ph, 1)),
            "false_alerts_per_10k_benign": float(1e4 * (block & (y == 0)).sum() / max(n_ben, 1)), "n": n}


def n15_base_rate(test_df, p_test, p_cal, y_cal, bench: dict, alpha_fn=0.01, alpha_fp=0.001, max_per_rate=None, n_boot=1000):
    """For each official benchmark: AP, recall@FPR, and the ALLOW/BLOCK engine calibrated two ways —
       (a) CRC on the calibration split as is (prevalence ≈ training prevalence),
       (b) CRC with label-shift weights for the benchmark's base rate (N15).
    Per-scan targets: missed phishing <= alpha_fn, false blocks <= alpha_fp. Violation = observed > target."""
    ids = test_df.source_record_id.astype(str).values
    pos = {s: i for i, s in enumerate(ids)}
    y = test_df.harmonized_label.values.astype(int)
    benign_rows = np.array([pos[s] for s in bench["benign"] if s in pos], int)
    rows, per = [], []
    for folder, spec in bench["sets"].items():
        rate = spec["rate"]
        files = spec["files"][: max_per_rate] if max_per_rate else spec["files"]
        if not files or not len(benign_rows):
            continue
        thr = {}
        for kind, w in (("unweighted", None), ("weighted", SEL.label_shift_weights(y_cal, rate))):
            ta = SEL.crc_threshold(p_cal, y_cal, alpha_fn, "allow", weights=w)
            tb = SEL.crc_threshold(p_cal, y_cal, alpha_fp, "block", weights=w)
            thr[kind] = (min(ta, tb), tb)
        for j, ph in enumerate(files):
            ph_rows = np.array([pos[s] for s in ph if s in pos], int)
            if not len(ph_rows):
                continue
            r = np.r_[benign_rows, ph_rows]
            yy, pp = y[r], p_test[r]
            rec = {"benchmark": folder, "base_rate": rate, "file": j, "n_phish": len(ph_rows), "n_benign": len(benign_rows),
                   "ap": ap(yy, pp), "auc": auc(yy, pp)}
            for kind, (ta, tb) in thr.items():
                dm = decision_metrics(yy, pp, ta, tb)
                rec.update({f"{kind}_{k}": v for k, v in dm.items() if k != "n"})
                rec[f"{kind}_t_allow"], rec[f"{kind}_t_block"] = ta, tb
                rec[f"{kind}_violates_fn"] = dm["missed_phish_per_scan"] > alpha_fn
                rec[f"{kind}_violates_fp"] = dm["false_block_per_scan"] > alpha_fp
            per.append(rec)
    per = pd.DataFrame(per)
    if per.empty:
        return per, pd.DataFrame()
    for folder, g in per.groupby("benchmark", sort=False):
        row = {"benchmark": folder, "base_rate": g.base_rate.iloc[0], "n_benchmarks": len(g), "n_phish_mean": g.n_phish.mean()}
        for k in ("ap", "unweighted_precision_block", "weighted_precision_block", "unweighted_recall_block", "weighted_recall_block",
                  "unweighted_false_alerts_per_10k_benign", "weighted_false_alerts_per_10k_benign",
                  "unweighted_false_block_per_scan", "weighted_false_block_per_scan", "unweighted_coverage", "weighted_coverage"):
            ci = boot_ci(g[k].values, n_boot)
            row.update({k: ci["mean"], f"{k}_lo": ci["lo"], f"{k}_hi": ci["hi"]})
        for kind in ("unweighted", "weighted"):
            row[f"{kind}_fp_violation_rate"] = float(g[f"{kind}_violates_fp"].mean())
            row[f"{kind}_fn_violation_rate"] = float(g[f"{kind}_violates_fn"].mean())
        rows.append(row)
    return per, pd.DataFrame(rows)


def spearman_perm(x, y, n_mc=20000, seed=0):
    """Spearman's rho with a two-sided PERMUTATION p-value: exact over all n! orders for n <= 9, Monte Carlo otherwise
    (v1.10: 9 periods, 362,880 orders, are enumerated too; with 20,000 sampled orders a small p-value depended on the seed).
    v1.7: scipy's t-approximation is anti-conservative on the few time bins of N16 (a perfect order of 4 points gets p = 0,
    while its exact p is 2/24 = 0.083)."""
    import itertools
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    rx, ry = rankdata(x[keep]), rankdata(y[keep])
    n = len(rx)
    if n < 3:
        return float("nan"), float("nan")

    def rho(a, b):
        a = (a - a.mean()) / a.std()
        b = (b - b.mean(axis=-1, keepdims=True)) / b.std(axis=-1, keepdims=True)
        return (b * a).mean(axis=-1)
    r0 = float(rho(rx, ry[None, :])[0])
    if n <= 9:
        perm = np.array(list(itertools.permutations(ry)))
        return r0, float(np.mean(np.abs(rho(rx, perm)) >= abs(r0) - 1e-9))
    rng = np.random.default_rng(seed)
    perm = rng.permuted(np.tile(ry, (n_mc, 1)), axis=1)
    return r0, float((np.sum(np.abs(rho(rx, perm)) >= abs(r0) - 1e-9) + 1) / (n_mc + 1))


def prior_pacc(s, r_pos, r_neg):
    """Label-free base-rate estimate of a batch of calibrated scores (probabilistic adjusted count, Bella et al. 2010):
    under label shift E[s] = pi * E[s|1] + (1 - pi) * E[s|0], with the class means taken on the labelled calibration split."""
    tpr, fpr = float(np.mean(r_pos)), float(np.mean(r_neg))
    if tpr - fpr < 1e-6:
        return float("nan")
    return float(np.clip((float(np.mean(s)) - fpr) / (tpr - fpr), 0.0, 1.0))


def ks_label_shift_adjusted(s, r_pos, r_neg, pi):
    """KS distance between a batch's scores and the calibration mixture re-weighted to base rate `pi`:
    sup_x |F_batch(x) - (pi F_1(x) + (1 - pi) F_0(x))|. Under pure label shift p(score | class) is unchanged, so this stays at
    sampling noise while the raw KS distance follows the base rate."""
    s, r1, r0 = np.sort(np.asarray(s, float)), np.sort(np.asarray(r_pos, float)), np.sort(np.asarray(r_neg, float))
    grid = np.unique(np.concatenate([s, r1, r0]))
    cdf = lambda a: np.searchsorted(a, grid, side="right") / max(len(a), 1)
    return float(np.max(np.abs(cdf(s) - (pi * cdf(r1) + (1 - pi) * cdf(r0)))))


def n16_temporal(test_df, scores: dict, p_ref, y_ref=None, min_n=200, min_class=20, freq="auto", min_bins=6):
    """N16 — AUC/AP per time bin and model on the temporal test split + LABEL-FREE drift statistics. Spearman rho(drift, AUC)
    tests whether a drift alarm tracks real decay.
    v1.7: (i) bins are calendar months when at least `min_bins` months qualify (>= min_n rows and >= min_class of EACH class),
    otherwise ISO weeks — the PhreshPhish temporal test spans three months, i.e. three monthly points, too few for a
    correlation (a Spearman test on 4 points cannot reach p < 0.05; on 5 only with a perfect order); (ii) besides the raw KS distance to the calibration scores, a label-shift-adjusted KS distance: the
    calibration classes are re-weighted to the bin's base rate estimated WITHOUT labels (prior_pacc), so a change of the
    phishing share alone (N15's label shift) no longer raises the alarm; what is left is drift of the classes themselves.
    The verdict uses the adjusted statistic; the raw one is reported with its correlation with the base rate. By construction
    the adjusted statistic cannot see drift that mimics a base-rate change (phishing that starts to score like benign looks
    like fewer phishing URLs); no statistic of unlabelled scores can."""
    from scipy.stats import ks_2samp
    ts = pd.to_datetime(test_df.collection_timestamp, errors="coerce", utc=True)
    if ts.notna().sum() < min_n:
        return pd.DataFrame(), {"status": "NOT_RUN", "reason": "no usable timestamps"}
    y = test_df.harmonized_label.values.astype(int)
    tl = ts.dt.tz_localize(None)

    def bins_for(f):
        per = tl.dt.to_period(f)
        ok = []
        for b in sorted(per.dropna().unique()):
            m = (per == b).values
            npos = int(y[m].sum())
            if m.sum() >= min_n and npos >= min_class and int(m.sum()) - npos >= min_class:
                ok.append((b, m))
        return ok
    cands = ["M", "W"] if freq == "auto" else [freq]
    found = {f: bins_for(f) for f in cands}
    use = next((f for f in cands if len(found[f]) >= min_bins), max(cands, key=lambda f: len(found[f])))
    unit = {"M": "month", "W": "week", "D": "day"}.get(use, use)
    main = next(iter(scores))
    have_ref = y_ref is not None and len(y_ref) == len(p_ref) and len(np.unique(y_ref)) == 2
    r1, r0 = (p_ref[np.asarray(y_ref) == 1], p_ref[np.asarray(y_ref) == 0]) if have_ref else (None, None)
    rows = []
    for b, m in found[use]:
        sm = scores[main][m]
        r = {"period": str(b), "period_start": str(b.start_time.date()), "n": int(m.sum()), "pos_rate": float(y[m].mean()),
             "ks_drift": float(ks_2samp(sm, p_ref).statistic)}
        if have_ref:
            pi = prior_pacc(sm, r1, r0)
            r["pos_rate_est_label_free"] = pi
            r["ks_drift_adjusted"] = ks_label_shift_adjusted(sm, r1, r0, pi) if np.isfinite(pi) else float("nan")
        for name, p in scores.items():
            r[f"auc_{name}"], r[f"ap_{name}"] = auc(y[m], p[m]), ap(y[m], p[m])
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(0, "month", df.period_start.str[:7] if unit == "month" else df.period_start)
    summ = {"status": "COMPLETED", "bin": unit, "n_bins": len(df), "n_months": len(df) if unit == "month" else
            int(pd.Series([d[:7] for d in df.get("period_start", [])]).nunique()), "main_model": main,
            "bins_available": {f: len(v) for f, v in found.items()}, "min_n": min_n, "min_class": min_class}
    if len(df) >= 5:
        a = df[f"auc_{main}"].values
        rho, pv = spearman_perm(df.ks_drift, a)
        rb, pb = spearman_perm(df.ks_drift, df.pos_rate)
        slope = float(np.polyfit(np.arange(len(df)), a, 1)[0])
        summ.update({"spearman_raw_drift_vs_auc": float(rho), "spearman_raw_p": float(pv),
                     "spearman_raw_drift_vs_pos_rate": float(rb), "spearman_raw_vs_pos_rate_p": float(pb),
                     "auc_slope_per_bin": slope, "auc_first": float(a[0]), "auc_last": float(a[-1]),
                     "auc_min": float(a.min()), "auc_max": float(a.max())})
        if unit == "month":
            summ["auc_slope_per_month"] = slope
        if have_ref and df.ks_drift_adjusted.notna().sum() >= 5:
            ra, pa = spearman_perm(df.ks_drift_adjusted, a)
            summ.update({"spearman_drift_vs_auc": float(ra), "spearman_p": float(pa), "drift_statistic": "label-shift-adjusted KS",
                         "prior_est_mae": float(np.nanmean(np.abs(df.pos_rate_est_label_free - df.pos_rate)))})
        else:
            summ.update({"spearman_drift_vs_auc": float(rho), "spearman_p": float(pv), "drift_statistic": "raw KS"})
    else:
        summ["reason"] = f"fewer than 5 {unit}s with >= {min_n} URLs and >= {min_class} of each class"
    return df, summ


def n17_brand_split(train_df, k_holdout=10, top=40, seed=0):
    """Choose held-out brands among the `top` most frequent impersonated brands (every 4th by frequency rank, then a seeded
    shuffle) so that held-out brands span frequent and rarer targets. Returns (held-out brand set, brand series)."""
    br = train_df.template_id.fillna("").astype(str).str.replace("brand:", "", regex=False).str.strip().str.lower()
    ph = br[(train_df.harmonized_label == 1).values & br.ne("").values & ~br.isin(["none", "nan", "unknown", "other"]).values]
    vc = ph.value_counts()
    cands = list(vc.index[:top])
    if len(cands) < 4:
        return set(), br
    rng = np.random.default_rng(seed)
    pick = cands[::4]
    rng.shuffle(pick)
    return set(pick[:k_holdout]), br


def learning_curve(Xtr, ytr, Xva, yva, sizes, alpha, seed=42):
    rows = []
    rng = np.random.default_rng(seed)
    order = rng.permutation(Xtr.shape[0])
    for s in sizes:
        n = Xtr.shape[0] if s is None else min(int(s), Xtr.shape[0])
        idx = np.sort(order[:n])
        if len(np.unique(ytr[idx])) < 2:
            continue
        t0 = time.perf_counter()
        m = HashedCharLR(alpha=alpha, seed=seed).fit(None, ytr[idx], X=Xtr[idx])
        rows.append({"n_train": n, "train_auc": auc(ytr[idx], m.predict_proba(X=Xtr[idx])), "val_auc": auc(yva, m.predict_proba(X=Xva)),
                     "fit_s": round(time.perf_counter() - t0, 2)})
    df = pd.DataFrame(rows)
    if len(df):
        df["gap"] = df.train_auc - df.val_auc
    return df


def perm_ci(vals, level=0.99):
    """Mean of the permuted-label AUCs and the half-width of its t-interval."""
    from scipy.stats import t as tdist
    v = np.asarray(vals, float)
    return float(v.mean()), float(tdist.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def perm_passes(vals, half_width=0.05):
    """v1.7 OC rule (i): the 99% interval of the mean permuted-label AUC contains 0.5 and is at most +-half_width wide."""
    m, h = perm_ci(vals)
    return bool(m - h <= 0.5 <= m + h and h <= half_width)


def permutation_sanity(Xtr, ytr, Xva, yva, alpha, n=50000, seed=7, n_perm=40, max_perm=200, half_width=0.05, real_val_auc=None):
    """Labels shuffled within training: in a leakage-free pipeline the MEAN validation AUC over shuffles is 0.5.
    v1.7: one permuted model is far from 0.5 in either direction (sd ~0.1 on PhreshPhish: the noise-fitted weight vector
    projects at random on the class difference), so the v1.6 rule on the mean of five shuffles (|mean - 0.5| <= 0.03) could not
    tell a clean pipeline from chance noise (0.549 +- 0.085 on a clean GPU run; 0.552 +- 0.079 for the first five of 40
    shuffles here). Now: at least `n_perm` shuffles, more (up to `max_perm`) until the 99% t-interval of the mean is at most
    +-`half_width`; the check passes when that interval contains 0.5. Also returns the permutation-test p-value of the real
    validation AUC (Ojala & Garriga 2010), i.e. how often a permuted model does as well as the real one."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(Xtr.shape[0], min(n, Xtr.shape[0]), replace=False)
    vals = []
    while True:
        yp = rng.permutation(ytr[idx])
        m = HashedCharLR(alpha=alpha, seed=seed + len(vals)).fit(None, yp, X=Xtr[idx])
        vals.append(auc(yva, m.predict_proba(X=Xva)))
        if len(vals) >= max(n_perm, 2) and (perm_ci(vals)[1] <= half_width or len(vals) >= max_perm):
            break
    mean, h = perm_ci(vals)
    out = {"n": int(len(idx)), "n_perm": len(vals), "val_auc_permuted_labels": mean,
           "val_auc_permuted_labels_sd": float(np.std(vals, ddof=1)), "ci99_lo": mean - h, "ci99_hi": mean + h,
           "half_width_target": half_width, "passes": perm_passes(vals, half_width),
           "rule": "99% t-interval of the mean over shuffles contains 0.5 and is at most +-half_width wide",
           "values": [round(float(v), 4) for v in vals]}
    if real_val_auc is not None and np.isfinite(real_val_auc):
        out["real_val_auc"] = float(real_val_auc)
        out["permutation_test_p"] = float((1 + sum(v >= real_val_auc for v in vals)) / (1 + len(vals)))
    return out


FORMAT_FEATURES = ["has_scheme", "https", "www", "trailing_slash", "uppercase", "percent_encoding", "explicit_port", "fragment"]
_SCH = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_PORT = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?[^/?#]+:\d+")


def format_features(urls) -> np.ndarray:
    """N19 — presentation format only (no content): how the string is WRITTEN, not where it points. A corpus whose
    classes differ in these was collected or exported differently per class (a formatting shortcut)."""
    out = np.zeros((len(urls), len(FORMAT_FEATURES)), np.float32)
    for i, u in enumerate(urls):
        s = u if isinstance(u, str) else ""
        rest = _SCH.sub("", s)
        out[i] = (bool(_SCH.match(s)), s.lower().startswith("https://"), rest.lower().startswith("www."), s.endswith("/"),
                  any(c.isupper() for c in s), "%" in s, bool(_PORT.match(s)), "#" in s)
    return out


def canonical_view(urls) -> list:
    """N19 — format-invariant view: scheme dropped, host lower-cased, 'www.' removed, default port removed, path
    percent-decoded, trailing slash removed, query sorted, fragment dropped (urlutils.canonicalize), then the constant
    'http://' prefix removed. Identical for both classes and every corpus; uses no label."""
    from .urlutils import canonicalize
    return [canonicalize(u)[7:] if isinstance(u, str) else "" for u in urls]


def format_probe(frame, seed=0, n_boot=200):
    """AUC of a classifier that sees ONLY the 8 format features, on a domain-grouped held-out part of one corpus."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = frame.reset_index(drop=True)
    y = d.harmonized_label.values.astype(int)
    if len(d) < 100 or len(np.unique(y)) < 2:
        return None
    F = format_features(d.payload.values)
    g = d.domain_key.fillna("").astype(str).values if "domain_key" in d else np.arange(len(d)).astype(str)
    u = np.unique(g)
    rng = np.random.default_rng(seed)
    test_g = set(rng.choice(u, max(1, int(0.3 * len(u))), replace=False))
    te = np.array([x in test_g for x in g])
    if len(np.unique(y[~te])) < 2 or len(np.unique(y[te])) < 2:
        return None
    m = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(F[~te], y[~te])
    p = m.predict_proba(F[te])[:, 1]
    from .stats import grouped_bootstrap_ci
    ci = grouped_bootstrap_ci(lambda a, b: SKM.roc_auc_score(a, b), y[te], p, g[te], n_iter=n_boot)
    prev = {f: (float(F[y == 1, j].mean()), float(F[y == 0, j].mean())) for j, f in enumerate(FORMAT_FEATURES)}
    return {"n": int(len(d)), "format_only_auc": ci["point"], "lo": ci["lo"], "hi": ci["hi"],
            **{f"phish_{f}": v[0] for f, v in prev.items()}, **{f"benign_{f}": v[1] for f, v in prev.items()}}


def _corpus_split(frame, seed=42):
    """Domain-grouped train / validation / test parts of one external corpus (same connected-component grouping as C8)."""
    d = frame.reset_index(drop=True).copy()
    if "domain_key" not in d:
        leakage.add_domain_key(d)
    split, groups = leakage.grouped_split(d, seed=seed)
    d["part"] = split.map({"train": "train", "validation": "val", "calibration": "test", "test_internal": "test"}).values
    return d


def multi_source_loco(corpora: dict, view: str, alpha: float, cap_train=150_000, seed=42, n_boot=200):
    """N20. corpora: {name: frame with payload, harmonized_label, domain_key, canonical_url_sha256, part}.
    Fits (i) single-source models (each corpus alone), (ii) one POOLED model on every corpus's train part (corpora equally
    weighted), (iii) one LEAVE-ONE-CORPUS-OUT model per corpus. Every test part is purged of URLs and registrable domains
    that occur in the training union of the model being scored (strict, per model)."""
    from scipy.sparse import vstack
    vec = HashedCharLR()
    txt = (lambda s: canonical_view(s)) if view == "canonical" else (lambda s: [u if isinstance(u, str) else "" for u in s])
    rng = np.random.default_rng(seed)
    parts = {}
    for name, d in corpora.items():
        tr = d[d.part == "train"]
        if len(tr) > cap_train:
            tr = tr.sample(cap_train, random_state=seed)
        parts[name] = {"train": tr, "test": d[d.part == "test"]}
        parts[name]["Xtr"] = vec.transform(txt(tr.payload.values))
        parts[name]["Xte"] = vec.transform(txt(parts[name]["test"].payload.values))

    def fit(names):
        X = vstack([parts[n]["Xtr"] for n in names])
        y = np.concatenate([parts[n]["train"].harmonized_label.values.astype(int) for n in names])
        w = np.concatenate([np.full(len(parts[n]["train"]), 1.0 / max(len(parts[n]["train"]), 1)) for n in names])
        from sklearn.linear_model import SGDClassifier
        clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=8, tol=None, random_state=seed)
        clf.fit(X, y, sample_weight=w * len(y) / w.sum())
        urls = set().union(*[set(parts[n]["train"].canonical_url_sha256.dropna()) for n in names])
        doms = set().union(*[set(parts[n]["train"].domain_key.dropna()) for n in names])
        return clf, urls, doms

    def score(model, name):
        clf, urls, doms = model
        t = parts[name]["test"]
        keep = ~t.canonical_url_sha256.isin(urls).values & ~t.domain_key.isin(doms).values
        y = t.harmonized_label.values.astype(int)[keep]
        if keep.sum() < 50 or len(np.unique(y)) < 2:
            return None, None, None, int(keep.sum())
        p = clf.predict_proba(parts[name]["Xte"][np.where(keep)[0]])[:, 1]
        g = t.domain_key.fillna("").astype(str).values[keep]
        return y, p, g, int(keep.sum())

    names = list(parts)
    models = {"pooled": fit(names)}
    for n in names:
        models[f"single:{n}"] = fit([n])
        if len(names) > 1:
            models[f"loco:{n}"] = fit([m for m in names if m != n])
    rows, deltas = [], []
    from .stats import grouped_bootstrap_ci
    for test_name in names:
        for mk, model in models.items():
            kind, src = (mk.split(":") + [None])[:2]
            y, p, g, n_kept = score(model, test_name)
            if y is None:
                continue
            ci = grouped_bootstrap_ci(lambda a, b: SKM.roc_auc_score(a, b), y, p, g, n_iter=n_boot)
            rows.append({"test_corpus": test_name, "model": mk, "kind": kind, "train_source": src or "all",
                         "in_distribution": kind == "pooled" or src == test_name, "n_test": n_kept,
                         "auc": ci["point"], "auc_lo": ci["lo"], "auc_hi": ci["hi"], "ap": ap(y, p)})
    res = pd.DataFrame(rows)
    return res


def n20_summary(res: pd.DataFrame, dev_name: str) -> dict:
    """Pre-registered contrast: on every corpus c != dev, LOCO (trained on all corpora but c) vs single-source dev model.
    Both never saw c. Paired by corpus; sign test + mean difference."""
    if res is None or res.empty:
        return {"status": "NOT_RUN"}
    out = []
    for c in res.test_corpus.unique():
        if c == dev_name:
            continue
        a = res[(res.test_corpus == c) & (res.model == f"loco:{c}")]
        b = res[(res.test_corpus == c) & (res.model == f"single:{dev_name}")]
        if len(a) and len(b):
            out.append({"corpus": c, "loco_auc": float(a.auc.iloc[0]), "single_dev_auc": float(b.auc.iloc[0]),
                        "delta": float(a.auc.iloc[0] - b.auc.iloc[0])})
    if not out:
        return {"status": "NOT_RUN", "reason": "fewer than two usable corpora"}
    d = pd.DataFrame(out)
    from scipy.stats import binomtest
    k = int((d.delta > 0).sum())
    return {"status": "COMPLETED", "per_corpus": out, "mean_delta": float(d.delta.mean()), "n_corpora": int(len(d)),
            "n_improved": k, "sign_test_p": float(binomtest(k, len(d), 0.5, alternative="greater").pvalue) if len(d) else float("nan")}


def _pick_dev(ext: dict):
    """Largest real URL corpus available, in this order. D02 brings the temporal test, base-rate benchmarks and brands."""
    for pre in ("D02", "D06", "D14"):
        k = next((k for k in ext if k.startswith(pre) and ("train" in k or pre != "D02")), None)
        if k:
            return k
    return None


def stage_real_world(st):
    """Notebook section 18c. Development corpus: PhreshPhish (D02) when acquired; otherwise PhiUSIIL (D06) or Ebbu2017
    (D14), in which case the PhreshPhish-only parts (temporal test, N15 benchmarks, N16, N17) are reported NOT_RUN."""
    from .features import encode_chars, lexical_matrix
    root, prof = Path(st.cfg.root), st.cfg.profile
    R = root / "07_RESULTS" / "real_world"
    R.mkdir(parents=True, exist_ok=True)
    ext = getattr(st, "external", {}) or {}
    ktr = _pick_dev(ext)
    kte = next((k for k in ext if k.startswith("D02") and "test" in k), None) if (ktr or "").startswith("D02") else None
    with st.reg.run("E40_real_world_corpus", resume=False) as r:
        if not ktr:
            r["status"] = "BLOCKED"
            r["reason"] = "no real URL corpus (D02, D06 or D14) acquired — run section 05 with network access"
            save_json({"status": "BLOCKED", "reason": r["reason"]}, R / "summary.json")
            st.real = {"status": "BLOCKED"}
            return st
        dev = _clean(ext[ktr])
        cap = getattr(prof, "real_max_urls", None)
        if cap and len(dev) > cap:
            dev = pd.concat([g.sample(min(len(g), cap // 2), random_state=0) for _, g in dev.groupby("harmonized_label")]).reset_index(drop=True)
        dev, removed = leakage.resolve_duplicates(dev)
        split, groups = leakage.grouped_split(dev, seed=42)
        dev["assigned_split"], dev["group_id"] = split.values, groups
        leakage.assert_no_leakage(dev)
        frozen = leakage.freeze_splits(dev, root, "REAL")
        if kte:
            test = _clean(ext[kte])
            leakage.add_domain_key(test)
            n0 = len(test)
            test = test[~test.canonical_url_sha256.isin(set(dev.canonical_url_sha256.dropna()))].reset_index(drop=True)
            test["domain_seen_in_dev"] = test.domain_key.isin(set(dev.domain_key.dropna())).values
        else:
            test, n0 = dev.iloc[:0].copy(), 0
            test["domain_seen_in_dev"] = np.zeros(0, bool)
        t_dev = pd.to_datetime(dev.collection_timestamp, errors="coerce", utc=True)
        t_te = pd.to_datetime(test.collection_timestamp, errors="coerce", utc=True)
        info = {"dev_source": ktr, "temporal_test_source": kte, "n_dev": len(dev), "dev_duplicates_removed": len(removed),
                "splits": dev.assigned_split.value_counts().to_dict(),
                "n_temporal_test": len(test), "temporal_test_removed_exact_url_overlap": int(n0 - len(test)),
                "temporal_test_share_seen_domain": float(test.domain_seen_in_dev.mean()) if len(test) else float("nan"),
                "dev_time_range": [str(t_dev.min()), str(t_dev.max())], "test_time_range": [str(t_te.min()), str(t_te.max())],
                "share_test_after_dev_max": float((t_te > t_dev.max()).mean()) if t_te.notna().any() and t_dev.notna().any() else None,
                "frozen": frozen}
        r.update(info)
        save_json(info, R / "corpus.json")
        print(json.dumps({k: v for k, v in info.items() if k != "frozen"}, indent=1, default=str))
    has_t = len(test) > 0
    y = dev.harmonized_label.values.astype(int)
    idx = {s: np.where(dev.assigned_split.values == s)[0] for s in leakage.SPLITS}
    tr, va, ca, te = idx["train"], idx["validation"], idx["calibration"], idx["test_internal"]
    yt = test.harmonized_label.values.astype(int)
    seeds = prof.real_seeds or prof.large_seeds or prof.seeds
    nan = float("nan")
    pt = (lambda f, X: f(X) if X.shape[0] else np.zeros(0, np.float32))
    scores = {"dev": {}, "test": {}}
    best_alpha = 1e-5
    with st.reg.run("E41_real_world_models", resume=False) as r:
        t0 = time.perf_counter()
        vec = HashedCharLR()
        X = vec.transform(dev.payload.values)
        Xt = vec.transform(test.payload.values)
        best_alpha, grid = select_alpha(X[tr], y[tr], X[va], y[va], seed=42)
        write_table(grid, R / "oc_alpha_selection")
        lc = learning_curve(X[tr], y[tr], X[va], y[va], prof.learning_curve_sizes, best_alpha)
        write_table(lc, R / "oc_learning_curve")
        perm = permutation_sanity(X[tr], y[tr], X[va], y[va], best_alpha,
                                  real_val_auc=float(grid.loc[grid.alpha == best_alpha, "val_auc"].iloc[0]))
        per_seed = []
        hlr = [HashedCharLR(alpha=best_alpha, seed=s).fit(None, y[tr], X=X[tr]) for s in seeds]
        scores["dev"]["char_hash_LR"] = np.mean([m.predict_proba(X=X) for m in hlr], 0)
        scores["test"]["char_hash_LR"] = np.mean([pt(lambda Z: m.predict_proba(X=Z), Xt) for m in hlr], 0)
        for s, m in zip(seeds, hlr):
            per_seed.append({"model": "char_hash_LR", "seed": s, "val_auc": auc(y[va], m.predict_proba(X=X[va])),
                             "internal_auc": auc(y[te], m.predict_proba(X=X[te])),
                             "temporal_auc": auc(yt, m.predict_proba(X=Xt)) if has_t else nan})
        L = lexical_matrix(dev.payload.values)
        Lt = lexical_matrix(test.payload.values) if has_t else np.zeros((0, L.shape[1]), np.float32)
        gb = lexical_hgb(L[tr], y[tr], L[va], y[va])
        scores["dev"]["lexical_HGB"] = gb.predict_proba(L)[:, 1]
        scores["test"]["lexical_HGB"] = pt(lambda Z: gb.predict_proba(Z)[:, 1], Lt)
        hist_rows = []
        try:
            import torch
            chars = encode_chars(dev.payload.values, 200).astype(np.int16)
            chars_t = encode_chars(test.payload.values, 200).astype(np.int16) if has_t else np.zeros((0, 200), np.int16)
            pd_, pt_ = [], []
            for s in seeds:
                net, hist, pred = train_char_cnn(chars, y, tr, va, s, prof.real_epochs, st.cfg.device, st.hw.get("batch", 256) * 2)
                hist_rows += [{"seed": s, **h} for h in hist]
                a = pred(chars)
                b = pred(chars_t) if has_t else np.zeros(0, np.float32)
                pd_.append(a)
                pt_.append(b)
                per_seed.append({"model": "CharCNN", "seed": s, "val_auc": auc(y[va], a[va]), "internal_auc": auc(y[te], a[te]),
                                 "temporal_auc": auc(yt, b) if has_t else nan, "epochs_run": len(hist)})
                del net
            scores["dev"]["CharCNN"], scores["test"]["CharCNN"] = np.mean(pd_, 0), np.mean(pt_, 0)
        except ImportError as e:
            r["charcnn"] = f"NOT_RUN: {e}"
        write_table(pd.DataFrame(hist_rows), R / "oc_charcnn_history")
        names = list(scores["dev"])
        w = fusion_weights([scores["dev"][n][va] for n in names], y[va])
        scores["dev"]["fusion"] = np.sum([wi * scores["dev"][n] for wi, n in zip(w, names)], 0)
        scores["test"]["fusion"] = np.sum([wi * scores["test"][n] for wi, n in zip(w, names)], 0) if has_t else np.zeros(0)
        cal = SEL.TemperatureScaler().fit(scores["dev"]["fusion"][ca], y[ca])
        scores["dev"]["fusion_cal"] = cal.transform(scores["dev"]["fusion"])
        scores["test"]["fusion_cal"] = cal.transform(scores["test"]["fusion"]) if has_t else np.zeros(0)
        rows = []
        seen = test.domain_seen_in_dev.values.astype(bool)
        for n in scores["dev"]:
            pdv, ptv = scores["dev"][n], scores["test"][n]
            rows.append({"model": n, "train_auc": auc(y[tr], pdv[tr]), "val_auc": auc(y[va], pdv[va]), "internal_auc": auc(y[te], pdv[te]),
                         "internal_ap": ap(y[te], pdv[te]), "temporal_auc": auc(yt, ptv) if has_t else nan,
                         "temporal_ap": ap(yt, ptv) if has_t else nan,
                         "temporal_auc_unseen_domains": auc(yt[~seen], ptv[~seen]) if has_t and (~seen).sum() > 50 else nan,
                         "internal_brier": float(np.mean((pdv[te] - y[te]) ** 2)),
                         "temporal_brier": float(np.mean((ptv - yt) ** 2)) if has_t else nan})
        res = pd.DataFrame(rows)
        res["overfit_gap_train_val"] = res.train_auc - res.val_auc
        res["optimism_val_minus_temporal"] = res.val_auc - res.temporal_auc
        write_table(res, R / "model_results")
        write_table(pd.DataFrame(per_seed), R / "per_seed")
        np.savez_compressed(R / "scores.npz", **{f"dev_{k}": v.astype(np.float32) for k, v in scores["dev"].items()},
                            **{f"test_{k}": np.asarray(v, np.float32) for k, v in scores["test"].items()}, y_dev=y, y_test=yt,
                            split=dev.assigned_split.values.astype("U16"))
        oc = {"best_alpha": best_alpha, "permutation_sanity": perm, "fusion_weights": dict(zip(names, map(float, w))),
              "max_train_val_gap": float(res.overfit_gap_train_val.max()), "runtime_s": round(time.perf_counter() - t0, 1)}
        save_json(oc, R / "overfitting_control.json")
        r.update(oc)
        print(res.round(4).to_string(index=False))
    main = "fusion_cal"
    with st.reg.run("E42_N15_base_rate", resume=False) as r:
        bench = load_benchmarks(root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / "PHRESHPHISH") if has_t else {}
        for f in ("n15_per_benchmark", "n15_base_rate_summary"):
            for suf in (".csv", ".parquet"):
                (R / f).with_suffix(suf).unlink(missing_ok=True)
        if not bench:
            r["status"] = "BLOCKED"
            r["reason"] = ("benchmark/*.txt not present (acquisition of D02 benchmarks failed or was skipped)" if has_t
                           else "needs the PhreshPhish temporal test split (D02)")
        else:
            max_per = None if prof.name in ("FULL_RESEARCH",) else (5 if prof.name == "SMOKE" else 60)
            per, n15 = n15_base_rate(test, scores["test"][main], scores["dev"][main][ca], y[ca], bench, max_per_rate=max_per,
                                     n_boot=prof.bootstrap_iters)
            write_table(per, R / "n15_per_benchmark")
            write_table(n15, R / "n15_base_rate_summary")
            r["rows"] = len(per)
            if len(n15):
                print(n15[["benchmark", "n_benchmarks", "ap", "unweighted_fp_violation_rate", "weighted_fp_violation_rate",
                           "unweighted_precision_block", "weighted_precision_block"]].round(4).to_string(index=False))
    with st.reg.run("E43_N16_temporal_drift", resume=False) as r:
        if has_t:
            tmp, summ = n16_temporal(test, {k: scores["test"][k] for k in [main] + [k for k in scores["test"] if k not in (main, "fusion")]},
                                     scores["dev"][main][ca], y_ref=y[ca], min_n=max(50, min(200, len(test) // 20)))
        else:
            tmp, summ = pd.DataFrame(), {"status": "NOT_RUN", "reason": "no temporal test split (needs D02)"}
            r["status"] = "NOT_RUN"
        write_table(tmp, R / "n16_monthly")
        save_json(summ, R / "n16_summary.json")
        r.update({k: v for k, v in summ.items() if not isinstance(v, (list, dict))})
    with st.reg.run("E44_N17_leave_brand_out", resume=False) as r:
        held, br = n17_brand_split(dev)
        if not held:
            r["status"] = "NOT_RUN"
            r["reason"] = "too few impersonated-brand labels"
            n17 = {"status": "NOT_RUN"}
        else:
            is_h = br.isin(held).values & (y == 1)
            tr_b = tr[~is_h[tr]]
            m = HashedCharLR(alpha=best_alpha, seed=42).fit(None, y[tr_b], X=X[tr_b])
            pdv = m.predict_proba(X=X)
            ev = np.r_[te, va]
            ben = ev[y[ev] == 0]
            unseen = ev[is_h[ev]]
            seen = ev[(y[ev] == 1) & ~is_h[ev]]
            unseen_all = np.r_[unseen, tr[is_h[tr]]]
            rng = np.random.default_rng(0)

            def _a(pos):
                return auc(np.r_[np.zeros(len(ben)), np.ones(len(pos))], np.r_[pdv[ben], pdv[pos]]) if len(pos) else nan
            boots = []
            for _ in range(min(prof.bootstrap_iters, 500)):
                if not (len(seen) and len(unseen_all)):
                    break
                b0, b1, b2 = rng.choice(ben, len(ben)), rng.choice(seen, len(seen)), rng.choice(unseen_all, len(unseen_all))
                boots.append(auc(np.r_[np.zeros(len(b0)), np.ones(len(b1))], np.r_[pdv[b0], pdv[b1]])
                             - auc(np.r_[np.zeros(len(b0)), np.ones(len(b2))], np.r_[pdv[b0], pdv[b2]]))
            thr = np.quantile(pdv[va][y[va] == 0], .99)
            n17 = {"status": "COMPLETED", "held_out_brands": sorted(held), "n_unseen_brand_phish": int(len(unseen_all)),
                   "n_seen_brand_phish": int(len(seen)), "n_benign": int(len(ben)), "auc_seen_brands": _a(seen),
                   "auc_unseen_brands": _a(unseen_all), "delta_auc_seen_minus_unseen": float(np.mean(boots)) if boots else nan,
                   "delta_lo": float(np.quantile(boots, .025)) if boots else nan, "delta_hi": float(np.quantile(boots, .975)) if boots else nan,
                   "recall_at_val_1pct_fpr_unseen": float((pdv[unseen_all] >= thr).mean()) if len(unseen_all) else nan,
                   "recall_at_val_1pct_fpr_seen": float((pdv[seen] >= thr).mean()) if len(seen) else nan}
            r.update({k: v for k, v in n17.items() if not isinstance(v, list)})
        save_json(n17, R / "n17_leave_brand_out.json")
    corpora = {}
    dev_name = ktr.split(":")[0]
    corpora[dev_name] = dev.assign(part=dev.assigned_split.map({"train": "train", "validation": "val", "calibration": "test",
                                                                "test_internal": "test"}))
    try:
        from .largescale import _merge_same_dataset
        merged = _merge_same_dataset(dict(ext))
    except Exception:
        merged = dict(ext)
    for k, v in merged.items():
        did = k.split(":")[0]
        if did in corpora or k == kte or (did == "D02" and "train" in k) or did == "D12" and "train" in k:
            continue
        c = _clean(v)
        if len(c) >= 200 and c.harmonized_label.nunique() == 2:
            cap = getattr(prof, "ext_max_urls", None)
            if cap and len(c) > cap:
                c = pd.concat([g.sample(min(len(g), cap // 2), random_state=0) for _, g in c.groupby("harmonized_label")])
            corpora[did] = _corpus_split(c)
    if getattr(st, "df", None) is not None:
        c = _clean(st.df)
        if len(c) >= 200 and c.harmonized_label.nunique() == 2:
            corpora["D03"] = _corpus_split(c)
    view = "raw"
    with st.reg.run("E46_N19_format_shortcuts", resume=False) as r:
        probe_rows = []
        for name, d in corpora.items():
            pr = format_probe(d, n_boot=min(prof.bootstrap_iters, 200))
            if pr:
                probe_rows.append({"corpus": name, **pr})
        probes = pd.DataFrame(probe_rows)
        write_table(probes, R / "n19_format_probe")
        comp = []
        for v_ in ("raw", "canonical"):
            T = (lambda s: canonical_view(s)) if v_ == "canonical" else (lambda s: [u if isinstance(u, str) else "" for u in s])
            Xv = HashedCharLR().transform(T(dev.payload.values))
            m = HashedCharLR(alpha=best_alpha, seed=42).fit(None, y[tr], X=Xv[tr])
            comp.append({"view": v_, "corpus": dev_name, "role": "in-corpus (internal test)", "auc": auc(y[te], m.predict_proba(X=Xv[te]))})
            dev_urls, dev_dom = set(dev.canonical_url_sha256.dropna()), set(dev.domain_key.dropna())
            for name, d in corpora.items():
                if name == dev_name:
                    continue
                t = d[d.part != "train"]
                t = t[~t.canonical_url_sha256.isin(dev_urls) & ~t.domain_key.isin(dev_dom)]
                if len(t) < 50 or t.harmonized_label.nunique() < 2:
                    continue
                role = "external validation" if name in ("D05", "D06", "D12") else "external test"
                comp.append({"view": v_, "corpus": name, "role": role,
                             "auc": auc(t.harmonized_label.values, m.predict_proba(X=HashedCharLR().transform(T(t.payload.values))))})
        comp = pd.DataFrame(comp)
        write_table(comp, R / "n19_view_comparison")
        sel_rows = comp[comp.role == "external validation"]
        basis = "external validation" if len(sel_rows) else "external test (no external-validation corpus available: reported, not selected)"
        if len(sel_rows):
            mv = sel_rows.groupby("view").auc.mean()
            view = "canonical" if mv.get("canonical", 0) > mv.get("raw", 0) else "raw"
        n19 = {"status": "COMPLETED", "selected_view": view, "selection_basis": basis,
               "in_corpus_auc_raw": float(comp[(comp.view == "raw") & (comp.corpus == dev_name)].auc.mean()) if len(comp) else nan,
               "in_corpus_auc_canonical": float(comp[(comp.view == "canonical") & (comp.corpus == dev_name)].auc.mean()) if len(comp) else nan,
               "cross_corpus_auc_raw": float(comp[(comp.view == "raw") & (comp.corpus != dev_name)].auc.mean()) if len(comp) else nan,
               "cross_corpus_auc_canonical": float(comp[(comp.view == "canonical") & (comp.corpus != dev_name)].auc.mean()) if len(comp) else nan,
               "max_format_only_auc": float(probes.format_only_auc.max()) if len(probes) else nan,
               "corpus_max_format_only_auc": str(probes.sort_values("format_only_auc").corpus.iloc[-1]) if len(probes) else None}
        save_json(n19, R / "n19_summary.json")
        r.update({k: v for k, v in n19.items() if not isinstance(v, (list, dict))})
        print(probes[["corpus", "n", "format_only_auc", "lo", "hi"]].round(4).to_string(index=False) if len(probes) else "no corpus for the probe")
        print(comp.round(4).to_string(index=False) if len(comp) else "")
    with st.reg.run("E47_N20_multi_source_loco", resume=False) as r:
        if len(corpora) < 2:
            r["status"] = "NOT_RUN"
            r["reason"] = "needs at least two real URL corpora"
            n20, loco = {"status": "NOT_RUN", "reason": r["reason"]}, pd.DataFrame()
        else:
            cap = getattr(prof, "ext_max_urls", None) or 150_000
            nb = min(prof.bootstrap_iters, 200)
            loco = pd.concat([multi_source_loco(corpora, v_, best_alpha, cap_train=cap, n_boot=nb).assign(view=v_)
                              for v_ in ("canonical", "raw")], ignore_index=True)
            prim = loco[loco.view == "canonical"]
            n20 = {**n20_summary(prim, dev_name), "view": "canonical (primary); raw = sensitivity", "corpora": list(corpora),
                   "raw_view": {k: v for k, v in n20_summary(loco[loco.view == "raw"], dev_name).items() if k != "per_corpus"},
                   "view_selected_on_external_validation_N19": view}
            r.update({k: v for k, v in n20.items() if not isinstance(v, (list, dict))})
            print(prim.pivot_table(index="test_corpus", columns="model", values="auc").round(4).to_string())
        write_table(loco, R / "n20_loco")
        save_json(n20, R / "n20_summary.json")
    summ = summarise(R)
    save_json(summ, R / "summary.json")
    set_verdicts(root, summ["verdicts"])
    st.real = {"dev": dev, "test": test, "scores": scores, "summary": summ, "has_temporal": has_t}
    print(json.dumps(summ["verdicts"], indent=1))
    return st


def summarise(R: Path) -> dict:
    """Pre-registered decision rules (fixed before the GPU run)."""
    R = Path(R)
    rd = lambda n: json.loads((R / n).read_text(encoding="utf-8")) if (R / n).exists() else {}
    v = {}
    oc = rd("overfitting_control.json")
    if oc:
        perm = oc.get("permutation_sanity", {}).get("val_auc_permuted_labels", float("nan"))
        mr = pd.read_csv(R / "model_results.csv") if (R / "model_results.csv").exists() else pd.DataFrame()
        sel = mr[mr.model == "fusion_cal"].iloc[0] if len(mr) and (mr.model == "fusion_cal").any() else None
        bias = abs(sel.val_auc - sel.internal_auc) if sel is not None else float("nan")
        lc = pd.read_csv(R / "oc_learning_curve.csv") if (R / "oc_learning_curve.csv").exists() else pd.DataFrame()
        shrink = bool(len(lc) >= 2 and lc.gap.iloc[-1] < lc.gap.iloc[0])
        ps = oc.get("permutation_sanity", {})
        if "passes" in ps:
            perm_ok = bool(ps["passes"])
            pci = f" (99% CI [{ps['ci99_lo']:.3f}, {ps['ci99_hi']:.3f}], {ps['n_perm']} shuffles)"
        else:
            k = int(ps.get("n_perm", 5))
            sd1 = float(ps.get("val_auc_permuted_labels_sd", float("nan"))) * np.sqrt(k / max(k - 1, 1))
            from scipy.stats import t as tdist
            h = float(tdist.ppf(0.995, max(k - 1, 1)) * sd1 / np.sqrt(k))
            perm_ok = bool(perm - h <= 0.5 <= perm + h and h <= 0.05)
            pci = (f" (99% CI [{perm - h:.3f}, {perm + h:.3f}] from {k} shuffles" +
                   ("; too wide to conclude: v1.7 runs >= 40 shuffles)" if h > 0.05 else ")"))
        ok = perm_ok and bias <= 0.02 and shrink
        v["OC"] = (("SUPPORTED" if ok else "NOT_SUPPORTED") + f" (permuted-label val AUC {perm:.3f}{pci}; |val - internal test| AUC {bias:.3f}; "
                   f"train-val gap {lc.gap.iloc[0] if len(lc) else float('nan'):.3f} -> {lc.gap.iloc[-1] if len(lc) else float('nan'):.3f} "
                   f"as n grows)", "real_world/overfitting_control.json")
    p = R / "n15_base_rate_summary.csv"
    if p.exists() and p.stat().st_size > 5:
        n15 = pd.read_csv(p)
        low = n15[n15.base_rate <= 0.01]
        if len(low):
            u, w = low.unweighted_fp_violation_rate.mean(), low.weighted_fp_violation_rate.mean()
            ru, rw = low.unweighted_recall_block.mean(), low.weighted_recall_block.mean()
            useful = rw >= 0.5 * ru and rw > 0
            v["N15"] = (("SUPPORTED" if w <= 0.1 and w < u and useful else "NOT_SUPPORTED") +
                        f" (false-block target violated in {u:.0%} of low-base-rate benchmarks unweighted vs {w:.0%} weighted; "
                        f"BLOCK recall {ru:.3f} vs {rw:.3f})", "real_world/n15_base_rate_summary.csv")
    p18 = R / "n18_cross_source_consistency.csv"
    if p18.exists() and p18.stat().st_size > 5:
        n18 = pd.read_csv(p18)
        x = n18[(n18.corpus_a != n18.corpus_b) & (n18.shared_urls >= 50)]
        if len(x):
            worst = x.sort_values("conflict_rate").iloc[-1]
            v["N18"] = (("SUPPORTED" if worst.conflict_rate >= 0.01 else "NOT_SUPPORTED") +
                        f" (max cross-corpus label-conflict rate {worst.conflict_rate:.1%} on {int(worst.shared_urls):,} shared URLs: "
                        f"{worst.corpus_a} vs {worst.corpus_b})", "real_world/n18_cross_source_consistency.csv")
        else:
            v["N18"] = ("NOT_RUN (no corpus pair shares >= 50 canonical URLs)", "real_world/n18_cross_source_consistency.csv")
    n16 = rd("n16_summary.json")
    if n16.get("status") == "COMPLETED" and "spearman_drift_vs_auc" in n16:
        rho, pv = n16["spearman_drift_vs_auc"], n16["spearman_p"]
        unit = n16.get("bin", "month")
        slope = n16.get("auc_slope_per_bin", n16.get("auc_slope_per_month", float("nan")))
        extra = (f"; raw KS vs base rate ρ = {n16['spearman_raw_drift_vs_pos_rate']:.2f}"
                 if "spearman_raw_drift_vs_pos_rate" in n16 else "")
        v["N16"] = (("SUPPORTED" if rho <= -0.4 and pv < 0.05 else "NOT_SUPPORTED") +
                    f" ({n16.get('drift_statistic', 'raw KS')} over {n16.get('n_bins', n16.get('n_months'))} {unit}s: "
                    f"Spearman ρ(drift, AUC) = {rho:.2f}, p = {pv:.3g}; AUC slope {slope:+.4f}/{unit}{extra})",
                    "real_world/n16_summary.json")
    elif n16:
        v["N16"] = ("NOT_RUN (" + n16.get("reason", f"{n16.get('n_months', 0)} monthly bins: fewer than 5 time bins with both "
                                         "classes; v1.7 switches to ISO weeks") + ")", "real_world/n16_summary.json")
    n17 = rd("n17_leave_brand_out.json")
    if n17.get("status") == "COMPLETED":
        v["N17"] = (("SUPPORTED" if n17["delta_lo"] > 0 else "NOT_SUPPORTED") +
                    f" (AUC seen brands {n17['auc_seen_brands']:.3f} vs unseen {n17['auc_unseen_brands']:.3f}; "
                    f"Δ 95% CI [{n17['delta_lo']:.3f}, {n17['delta_hi']:.3f}])", "real_world/n17_leave_brand_out.json")
    n19 = rd("n19_summary.json")
    pp = R / "n19_format_probe.csv"
    if n19.get("status") == "COMPLETED" and pp.exists() and pp.stat().st_size > 5:
        pr = pd.read_csv(pp)
        shortcut = pr[(pr.format_only_auc >= 0.75) & (pr.lo > 0.6)]
        d_in = n19["in_corpus_auc_raw"] - n19["in_corpus_auc_canonical"]
        d_x = n19["cross_corpus_auc_canonical"] - n19["cross_corpus_auc_raw"]
        ok = len(shortcut) > 0 and d_in <= 0.01 and (d_x == d_x and d_x >= 0)
        v["N19"] = (("SUPPORTED" if ok else "NOT_SUPPORTED") +
                    f" (format-only AUC >= 0.75 on {len(shortcut)} of {len(pr)} corpora, max {pr.format_only_auc.max():.3f}; "
                    f"canonical view: in-corpus AUC change {-d_in:+.4f}, cross-corpus mean change {d_x:+.4f}; selected view: "
                    f"{n19['selected_view']} on {n19['selection_basis']})", "real_world/n19_format_probe.csv")
    n20 = rd("n20_summary.json")
    if n20.get("status") == "COMPLETED":
        share = n20["n_improved"] / max(n20["n_corpora"], 1)
        ok = n20["mean_delta"] > 0.01 and share >= 0.75
        v["N20"] = (("SUPPORTED" if ok else "NOT_SUPPORTED") +
                    f" (leave-one-corpus-out vs single-source on {n20['n_corpora']} unseen corpora: mean AUC change "
                    f"{n20['mean_delta']:+.4f}, improved on {n20['n_improved']}/{n20['n_corpora']}, sign-test p = {n20['sign_test_p']:.3g})",
                    "real_world/n20_loco.csv")
    elif n20:
        v["N20"] = ("NOT_RUN (" + n20.get("reason", "fewer than two corpora") + ")", "real_world/n20_summary.json")
    return {"verdicts": v}


SMALL_POS = 100


def auc_se(a, n_pos, n_neg):
    """Hanley & McNeil (1982) standard error of an AUC from the numbers of positives and negatives."""
    a = min(max(float(a), 1e-9), 1 - 1e-9)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)))


def red_flag_audit(root) -> pd.DataFrame:
    """v1.5 — scans every result table for scores at or above 0.999 (AUC, accuracy, F1, AP). A perfect score is either an
    INTENDED probe (a shortcut demonstration: length/format/version-only models, whose high score is the finding), a
    training-set score (a learning-curve diagnostic: small training sets are memorised by design), or a model claim that must
    be explained before submission (leakage, duplicates, a degenerate test set)."""
    root = Path(root)
    probe_words = ("shortcut", "length", "probe", "format", "version", "leak", "n1_", "n19", "oracle", "cfbench", "permut")
    fmt = {}
    fp = root / "07_RESULTS" / "real_world" / "n19_format_probe.csv"
    if fp.exists():
        try:
            fmt = pd.read_csv(fp).set_index("corpus")["format_only_auc"].astype(float).to_dict()
        except Exception:
            fmt = {}
    pos_cols = ("n_phish", "n_pos", "n_positive", "n_positives", "n_malicious")
    neg_cols = ("n_benign", "n_neg", "n_negative", "n_negatives", "n_legit")
    rows = []
    for p in sorted((root / "07_RESULTS").rglob("*.csv")):
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        cols = [c for c in df.columns if any(t in c.lower() for t in ("auc", "accuracy", "acc_", "f1", "pr_auc", "_ap"))
                and not any(t in c.lower() for t in ("_lo", "_hi", "_sd", "delta", "gap", "drop", "optimism"))]
        for c in cols:
            v = pd.to_numeric(df[c], errors="coerce")
            hit = v >= 0.999
            for i in np.where(hit.values)[0][:20]:
                ctx = " | ".join(str(df.iloc[i][k]) for k in df.columns[:3] if k != c)
                rel = p.relative_to(root).as_posix()
                npos = next((pd.to_numeric(df.iloc[i][k], errors="coerce") for k in pos_cols if k in df.columns), np.nan)
                nneg = next((pd.to_numeric(df.iloc[i][k], errors="coerce") for k in neg_cols if k in df.columns), np.nan)
                if c.lower().startswith("train") or "_train_" in c.lower():
                    kind = "training-set score (over-fitting diagnostic, not a test claim)"
                elif any(w in (rel + ctx + c).lower() for w in probe_words):
                    kind = "intended probe (shortcut demonstration)"
                elif np.isfinite(npos) and npos < SMALL_POS:
                    se = auc_se(float(v.iloc[i]), npos, nneg) if np.isfinite(nneg) else float("nan")
                    kind = (f"small-positive benchmark (n_pos = {int(npos)}; AUC standard error ~ {se:.3f}): sampling "
                            "variance of one draw, report the mean over draws, not a claim")
                else:
                    kind = "MODEL CLAIM - explain before submission"
                    r_ = df.iloc[i]
                    tc = str(r_["test_corpus"]) if "test_corpus" in df.columns else ""
                    ind = bool(r_["in_distribution"]) if "in_distribution" in df.columns else False
                    if ind and fmt.get(tc, 0) >= 0.95:
                        kind = f"in-corpus score of a corpus with a format shortcut (N19 format-only AUC {fmt[tc]:.3f}; not a claim)"
                rows.append({"file": rel, "column": c, "row": int(i), "context": ctx[:120], "value": float(v.iloc[i]), "kind": kind})
    out = pd.DataFrame(rows, columns=["file", "column", "row", "context", "value", "kind"])
    d = root / "07_RESULTS" / "final_summary"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "red_flags.csv", index=False)
    return out


def set_verdicts(root, verdicts: dict):
    p = Path(root) / "00_RESEARCH" / "novelty_registry" / "novelty_registry.csv"
    if not p.exists():
        return
    df = pd.read_csv(p, dtype=str).fillna("")
    for cid, (status, f) in verdicts.items():
        m = df.contribution_id == cid
        if m.any():
            df.loc[m, "validation_status"] = status
            df.loc[m, "evidence_files"] = f
            df.loc[m, "final_decision"] = "KEEP" if status.startswith("SUPPORTED") else "REPORT_AS_NEGATIVE" \
                if status.startswith("NOT_SUPPORTED") else "PENDING_EXPERIMENTS"
    df.to_csv(p, index=False)
