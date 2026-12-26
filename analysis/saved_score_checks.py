"""Exploratory checks on the saved scores of the reported run (no model is trained and no data are downloaded).

1. calibration_maps.csv   five calibration maps of the fused payload model of Track C, fitted on the calibration split
2. resampling.csv         false blocks, recall and allowed phishing on the temporal test re-sampled to four prevalences, with
                          thresholds of conformal risk control (CRC) calibrated at the training prevalence or weighted for the
                          true prevalence, and with weighted quantiles that omit the finite-sample correction
3. multi_source_bound.csv for PhishVN, the highest AUC that the single-source model can have on the URLs that both test parts share

Usage: python analysis/saved_score_checks.py        (from the root of the repository; needs numpy, pandas, scipy, scikit-learn)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "CIPHER_QR" / "07_RESULTS" / "real_world"
OUT = Path(__file__).resolve().parent / "results"
ALPHA_FP, ALPHA_FN = 0.001, 0.01  # per-scan targets: false blocks and missed phishing


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y, p, bins=15):
    i = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(np.abs(np.bincount(i, y, bins) - np.bincount(i, p, bins)).sum() / len(y))


def fit_none(p, y):
    return lambda q: q


def fit_temperature(p, y):
    z = logit(p)
    t = minimize_scalar(lambda T: log_loss(y, 1 / (1 + np.exp(-z / T))), bounds=(0.05, 20), method="bounded").x
    return lambda q: 1 / (1 + np.exp(-logit(q) / t))


def fit_platt(p, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
    return lambda q: m.predict_proba(logit(q)[:, None])[:, 1]


def fit_beta(p, y):
    def x(q):
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return np.c_[np.log(q), -np.log1p(-q)]
    m = LogisticRegression(C=1e6, max_iter=1000).fit(x(p), y)
    return lambda q: m.predict_proba(x(q))[:, 1]


def fit_isotonic(p, y):
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    return lambda q: m.predict(q)


def calibration_maps(z, split):
    cal, ti = split == "calibration", split == "test_internal"
    pd_, pt = z["dev_fusion"].astype(float), z["test_fusion"].astype(float)
    yd, yt = z["y_dev"].astype(int), z["y_test"].astype(int)
    pc, yc = pd_[cal], yd[cal]
    folds = np.random.default_rng(0).integers(0, 5, len(pc))
    rows = []
    for name, fit in (("none", fit_none), ("temperature", fit_temperature), ("platt", fit_platt), ("beta", fit_beta), ("isotonic", fit_isotonic)):
        cv = np.mean([log_loss(yc[folds == k], fit(pc[folds != k], yc[folds != k])(pc[folds == k])) for k in range(5)])
        g = fit(pc, yc)
        qi, qt = np.clip(g(pd_[ti]), 0, 1), np.clip(g(pt), 0, 1)
        rows.append({"map": name, "calibration_cv_log_loss": cv, "internal_ece": ece(yd[ti], qi), "internal_log_loss": log_loss(yd[ti], qi),
                     "temporal_ece": ece(yt, qt), "temporal_log_loss": log_loss(yt, qt)})
    return pd.DataFrame(rows)


def crc(p, y, alpha, kind, w):
    """Weighted CRC threshold, the rule of cipherqr.selective.crc_threshold (loss bound B = max(w))."""
    n, B = len(p), w.max()
    grid = np.unique(np.r_[0.0, p, 1 + 1e-9])
    s = y == (1 if kind == "allow" else 0)
    o = np.argsort(p[s])
    ps, cw = p[s][o], np.r_[0.0, np.cumsum(w[s][o])]
    i = np.searchsorted(ps, grid, side="left")
    risk = (cw[i] if kind == "allow" else cw[-1] - cw[i]) / n
    ok = n / (n + 1) * risk + B / (n + 1) <= alpha
    return float(grid[ok].max() if kind == "allow" else grid[ok].min())


def quantile_block(p, y, w):
    """Smallest calibration score whose weighted benign mass at or above it is at most ALPHA_FP, without correction."""
    o = np.argsort(p)
    above = np.cumsum((w[o] * (y[o] == 0))[::-1])[::-1] / w.sum()
    return float(p[o][np.searchsorted(-above, -ALPHA_FP, side="left")])


def resampling(z, split, reps=200):
    cal = split == "calibration"
    pc, yc = z["dev_fusion_cal"].astype(float)[cal], z["y_dev"].astype(int)[cal]
    pt, yt = z["test_fusion_cal"].astype(float), z["y_test"].astype(int)
    prior = yc.mean()
    i0, i1 = np.where(yt == 0)[0], np.where(yt == 1)[0]
    rng = np.random.default_rng(0)
    rows = []
    for pi in (0.001, 0.005, 0.01, 0.05):
        n1 = max(int(round(pi * len(i0) / (1 - pi))), 1)
        true = n1 / (n1 + len(i0))
        w = np.where(yc == 1, true / prior, (1 - true) / (1 - prior))
        thr = {"crc_training_prevalence": (crc(pc, yc, ALPHA_FN, "allow", np.ones(len(pc))), crc(pc, yc, ALPHA_FP, "block", np.ones(len(pc)))),
               "crc_true_prevalence": (crc(pc, yc, ALPHA_FN, "allow", w), crc(pc, yc, ALPHA_FP, "block", w)),
               "quantile_true_prevalence": (0.0, quantile_block(pc, yc, w))}
        for _ in range(reps):
            i = np.r_[rng.choice(i0, len(i0), replace=True), rng.choice(i1, n1, replace=False)]
            s, y = pt[i], yt[i]
            for v, (ta, tb) in thr.items():
                blk, alw = s >= tb, s < min(ta, tb)
                rows.append({"prevalence": pi, "thresholds": v, "false_blocks_per_1e4": 1e4 * (blk & (y == 0)).mean(),
                             "block_precision": y[blk].mean(), "block_recall": blk[y == 1].mean(),
                             "phishing_allowed": np.nan if v.startswith("quantile") else alw[y == 1].mean(),
                             "coverage": np.nan if v.startswith("quantile") else (blk | alw).mean()})
    t = pd.DataFrame(rows)
    g = t.groupby(["prevalence", "thresholds"], sort=False)
    out = g.mean()
    q = g.false_blocks_per_1e4
    out.insert(1, "false_blocks_lo", q.quantile(0.025))
    out.insert(2, "false_blocks_hi", q.quantile(0.975))
    out.insert(3, "share_of_replicates_above_target", q.apply(lambda v: (v > 1e4 * ALPHA_FP).mean()))
    return out.reset_index()


def multi_source_bound():
    """The test part of the leave-one-corpus-out model is a subset of that of the single-source model (its purge covers more
    sources). The class sizes are the only ones for which every saved AUC times twice their product is a whole number."""
    t = pd.read_csv(RES / "n20_loco.csv")
    t = t[t.test_corpus == "D05"]
    a, b = t[t.model == "single:D02"], t[t.model.isin(["loco:D05", "pooled"])]

    def product(x):
        n = int(x.n_test.iloc[0])
        k = np.arange(int(0.02 * n), n // 2)
        err = np.max([np.abs(v * 2 * k * (n - k) - np.round(v * 2 * k * (n - k))) for v in x.auc], axis=0)
        return n, int(k[err.argmin()])
    (n1, k1), (n2, k2) = product(a), product(b)
    single = float(a[a["view"] == "canonical"].auc.iloc[0])
    multi = float(b[(b["view"] == "canonical") & (b.model == "loco:D05")].auc.iloc[0])
    return pd.DataFrame([{"corpus": "PhishVN", "n_single": n1, "n_multi": n2, "auc_single": single, "auc_multi": multi,
                          "max_auc_single_on_common_urls": single * k1 * (n1 - k1) / (k2 * (n2 - k2))}])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    z = np.load(RES / "scores.npz", allow_pickle=False)
    split = z["split"].astype(str)
    for name, t in (("calibration_maps", calibration_maps(z, split)), ("resampling", resampling(z, split)), ("multi_source_bound", multi_source_bound())):
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(name, t.round(4).to_string(index=False), sep="\n")
