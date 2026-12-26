"""C7 — Risk-Controlled Selective Detection (ALLOW / BLOCK / ABSTAIN) and calibration.

ALLOW means "estimated risk below the calibrated operational threshold", never "safe".
Conformal guarantees hold only under exchangeability between calibration and test data; under
distribution shift we REPORT empirical violations instead of claiming guarantees.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class TemperatureScaler:
    def fit(self, p, y):
        z, y = _logit(p), np.asarray(y)

        def nll(t):
            q = np.clip(1 / (1 + np.exp(-z / t)), 1e-7, 1 - 1e-7)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        self.T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        return self

    def transform(self, p):
        return 1 / (1 + np.exp(-_logit(p) / self.T))


class IdentityScaler:
    """No post-hoc calibration (a candidate of select_calibrator, so a calibrator is used only when it helps)."""
    T = 1.0

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, float)


def _ece(y, p, n_bins=15):
    y, p = np.asarray(y), np.asarray(p, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(n_bins) if (idx == b).any()))


def group_folds(groups, seed=0):
    """Two folds made of WHOLE leakage groups (largest first, each to the smaller fold; random order among equal sizes)."""
    g = np.asarray(groups)
    u, inv, cnt = np.unique(g.astype(str), return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(u))
    order = order[np.argsort(-cnt[order], kind="stable")]
    side, tot = np.zeros(len(u), int), [0, 0]
    for k in order:
        f = int(tot[1] < tot[0])
        side[k] = f
        tot[f] += cnt[k]
    return side[inv]


def select_calibrator(p, y, seed=0, candidates=("none", "temperature", "platt", "isotonic"), groups=None):
    """v1.7 — chooses the post-hoc calibrator by two-fold cross-fitted ECE INSIDE the calibration split, then refits the winner
    on the whole split; no test data is touched. With `groups` (the leakage groups: registrable domain, canonical URL,
    payload) the folds are made of whole groups, so a calibrator is judged on groups it was not fitted on — as on the test
    split and in deployment. Temperature scaling (one parameter, NLL) raised the internal ECE in 4 of 5 GPU seeds (0.018 ->
    0.082 at T = 2.6; 0.027 -> 0.172 at T = 3.5 in the cloud check): the calibration and test splits are different sets of
    groups and a few large groups dominate where the model is confidently wrong. Identity, temperature, Platt and isotonic are
    candidates; identity wins ties. Returns (name, fitted calibrator, table of cross-fitted ECE)."""
    import pandas as pd
    p, y = np.asarray(p, float), np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    if groups is not None and len(np.unique(np.asarray(groups).astype(str))) >= 4:
        fold = group_folds(groups, seed)
    else:
        fold = np.zeros(len(y), int)
        for c in (0, 1):
            ix = np.where(y == c)[0]
            rng.shuffle(ix)
            fold[ix[: len(ix) // 2]] = 1
    make = {"none": IdentityScaler, "temperature": TemperatureScaler, "platt": PlattScaler, "isotonic": IsotonicScaler}
    rows = []
    for name in candidates:
        e = []
        for f in (0, 1):
            tr, te = fold != f, fold == f
            if len(np.unique(y[tr])) < 2 or not te.any():
                continue
            e.append(_ece(y[te], make[name]().fit(p[tr], y[tr]).transform(p[te])))
        rows.append({"calibrator": name, "cv_ece": float(np.mean(e)) if e else float("inf")})
    tab = pd.DataFrame(rows)
    best = str(tab.sort_values(["cv_ece"], kind="stable").iloc[0].calibrator)
    return best, make[best]().fit(p, y), tab


class PlattScaler:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e4).fit(_logit(p)[:, None], y)
        return self

    def transform(self, p):
        return self.m.predict_proba(_logit(p)[:, None])[:, 1]


class IsotonicScaler:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def transform(self, p):
        return self.m.predict(p)


CALIBRATORS = {"none": None, "temperature": TemperatureScaler, "platt": PlattScaler, "isotonic": IsotonicScaler}


def conformal_quantile(p_cal, y_cal, alpha=0.05, mondrian=True):
    """Nonconformity = 1 - p(true class). Returns per-class (Mondrian) or global quantile."""
    p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
    s = np.where(y_cal == 1, 1 - p_cal, p_cal)
    def q(sc):
        n = len(sc)
        k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
        return float(np.sort(sc)[k - 1]) if n else 1.0
    if mondrian:
        return {0: q(s[y_cal == 0]), 1: q(s[y_cal == 1])}
    g = q(s)
    return {0: g, 1: g}


def conformal_sets(p, qhat):
    p = np.asarray(p)
    in0 = p <= qhat[0]
    in1 = (1 - p) <= qhat[1]
    return np.stack([in0, in1], 1)


def crc_threshold(p_cal, y_cal, alpha, kind="allow", grid=None, weights=None):
    """kind='allow': largest τ with CRC bound on P(y=1 ∧ p<τ) <= alpha   (missed phishing per scan)
       kind='block': smallest τ with CRC bound on P(y=0 ∧ p>=τ) <= alpha (false blocks per scan)
    Losses are bounded by B=1 and monotone in τ, as required by CRC.

    v1.4: vectorised (sorted scores + cumulative sums): O(n log n) instead of O(n^2). With the 50k-code calibration
    split of the large corpora the v1.3 list comprehension took hours; results are identical (tested).
    weights (N15, optional): per-sample importance weights w_i for a KNOWN label shift (e.g. deployment base rate);
    the loss bound becomes B = max(w) and the empirical risk is the weighted mean. Validity is then empirical, not
    exact (weights are estimated from priors), and is reported as such."""
    p_cal, y_cal = np.asarray(p_cal, float), np.asarray(y_cal).astype(int)
    n = len(p_cal)
    if n == 0:
        return 0.0 if kind == "allow" else 1.0 + 1e-9
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    B = float(w.max()) if weights is not None else 1.0
    grid = np.unique(np.r_[0.0, np.sort(p_cal), 1.0 + 1e-9]) if grid is None else np.sort(np.asarray(grid, float))
    if kind == "allow":
        sel = y_cal == 1
        ps, ws = p_cal[sel], w[sel]
        o = np.argsort(ps)
        ps, cw = ps[o], np.r_[0.0, np.cumsum(ws[o])]
        risk = cw[np.searchsorted(ps, grid, side="left")] / n
        ok = (n / (n + 1)) * risk + B / (n + 1) <= alpha
        return float(grid[ok].max()) if ok.any() else 0.0
    sel = y_cal == 0
    ps, ws = p_cal[sel], w[sel]
    o = np.argsort(ps)
    ps, cw = ps[o], np.r_[0.0, np.cumsum(ws[o])]
    risk = (cw[-1] - cw[np.searchsorted(ps, grid, side="left")]) / n
    ok = (n / (n + 1)) * risk + B / (n + 1) <= alpha
    return float(grid[ok].min()) if ok.any() else 1.0 + 1e-9


def label_shift_weights(y_cal, target_prevalence):
    """N15 — importance weights for a known label shift: w(y) = π_target(y) / π_cal(y)."""
    y = np.asarray(y_cal).astype(int)
    pc = float(y.mean()) if len(y) else 0.5
    pc = min(max(pc, 1e-9), 1 - 1e-9)
    return np.where(y == 1, target_prevalence / pc, (1 - target_prevalence) / (1 - pc))


def ltt_threshold(p_cal, y_cal, alpha, delta=0.1, kind="allow", n_grid=200, min_n=None):
    """N11 — Learn-then-Test (fixed-sequence) control of a CONDITIONAL risk.
    kind='allow': largest τ such that, with probability >= 1-δ, P(y=1 | p<τ) <= α   (phishing among allowed codes)
    kind='block': smallest τ such that, with probability >= 1-δ, P(y=0 | p>=τ) <= α (benign among blocked codes)
    Each candidate is tested with an exact Clopper-Pearson upper bound; testing walks from the safest threshold outward and
    stops at the first rejection (fixed-sequence testing controls the family-wise error at δ without a Bonferroni penalty)."""
    from scipy.stats import beta
    p_cal, y_cal = np.asarray(p_cal, float), np.asarray(y_cal).astype(int)
    min_n = min_n or int(np.ceil(np.log(delta) / np.log(1 - alpha)))
    qs = np.unique(np.quantile(p_cal, np.linspace(0, 1, n_grid + 1)))
    if kind == "allow":
        best, seq = 0.0, qs[1:]
        for t in seq:
            sel = p_cal < t
            n, k = int(sel.sum()), int(y_cal[sel].sum())
            if n < min_n:
                continue
            ucb = beta.ppf(1 - delta, k + 1, n - k) if k < n else 1.0
            if ucb <= alpha:
                best = float(t)
            else:
                break
        return best
    best, seq = 1.0 + 1e-9, qs[::-1][1:]
    for t in seq:
        sel = p_cal >= t
        n, k = int(sel.sum()), int((1 - y_cal[sel]).sum())
        if n < min_n:
            continue
        ucb = beta.ppf(1 - delta, k + 1, n - k) if k < n else 1.0
        if ucb <= alpha:
            best = float(t)
        else:
            break
    return best


class ShiftGate:
    """N13 — conformal shift gate. Nonconformity = Mahalanobis distance of an embedding to the calibration embeddings
    (Ledoit-Wolf covariance); p-value against held-out calibration distances. p < γ  ->  ABSTAIN ('distribution_shift').
    Under exchangeability at most ≈γ of in-distribution inputs are gated (validity of the conformal p-value)."""

    def __init__(self, gamma=0.01):
        self.gamma = gamma

    def fit(self, emb_cal, emb_ref=None):
        """emb_ref: embeddings of ANOTHER set of groups (e.g. the validation split). With grouped splits, deployment codes come
        from new groups, so the conformal reference must also be new groups; otherwise benign between-group variation is
        flagged as shift (observed: 3.4 % gated instead of <= 1 %). Without emb_ref, half of emb_cal is used."""
        from sklearn.covariance import LedoitWolf
        e = np.asarray(emb_cal, float)
        if emb_ref is None:
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(e))
            a, ref = e[idx[: len(e) // 2]], e[idx[len(e) // 2:]]
        else:
            a, ref = e, np.asarray(emb_ref, float)
        self.lw = LedoitWolf().fit(a)
        self.ref = np.sort(self.lw.mahalanobis(ref))
        return self

    def pvalue(self, emb):
        d = self.lw.mahalanobis(np.asarray(emb, float))
        n = len(self.ref)
        return (n - np.searchsorted(self.ref, d, side="left") + 1) / (n + 1)

    def apply(self, decisions, emb):
        d = np.asarray(decisions, dtype=object).copy()
        d[self.pvalue(emb) < self.gamma] = "ABSTAIN"
        return d


def score_shift_alarm(p_deploy, p_ref, window=200, gamma=0.01, groups_ref=None, n_null=500, seed=0):
    """N13 (batch level) — label-free alarm on each window of consecutive deployment scores: KS distance to the reference
    scores (calibration ∪ validation). The alarm threshold is the (1-gamma) quantile of the same statistic under a GROUP-
    RESAMPLED null: the reference groups are split at random into halves A/B, and a window drawn from B is compared with A.
    Deployment codes come from new groups (grouped splits), so the null must contain between-group variation; a plain KS
    p-value fired on 17 % of in-distribution windows. Without groups_ref every code is its own group."""
    from scipy.stats import ks_2samp
    p_deploy, p_ref = np.asarray(p_deploy, float), np.asarray(p_ref, float)
    g = np.asarray(groups_ref) if groups_ref is not None else np.arange(len(p_ref))
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_null):
        half = rng.permutation(ug)[: len(ug) // 2]
        inb = np.isin(g, half)
        A, B = p_ref[~inb], p_ref[inb]
        if len(A) < 20 or len(B) < 20:
            continue
        null.append(ks_2samp(rng.choice(B, min(window, len(B)), replace=False), A).statistic)
    thr = float(np.quantile(null, 1 - gamma)) if null else np.inf
    alarm = np.zeros(len(p_deploy), bool)
    for a in range(0, len(p_deploy), window):
        w = p_deploy[a:a + window]
        if len(w) >= 20 and ks_2samp(w, p_ref).statistic > thr:
            alarm[a:a + window] = True
    return alarm


class SelectiveEngine:
    """Decision engine. Methods: 'confidence' (two thresholds), 'conformal' (set size), 'crc' (risk control)."""

    def __init__(self, method="crc", alpha_fn=0.01, alpha_fp=0.05, conf=0.9, calibrator="temperature", mondrian=True, delta=0.1):
        self.method, self.alpha_fn, self.alpha_fp, self.conf, self.delta = method, alpha_fn, alpha_fp, conf, delta
        self.cal_name, self.mondrian = calibrator, mondrian

    def fit(self, p_cal, y_cal):
        p_cal = np.asarray(p_cal)
        C = CALIBRATORS[self.cal_name]
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(p_cal))
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
        self.cal = C().fit(p_cal[a], np.asarray(y_cal)[a]) if C else None
        pc = self.transform(p_cal[b])
        yc = np.asarray(y_cal)[b]
        if self.method == "crc":
            self.t_allow = crc_threshold(pc, yc, self.alpha_fn, "allow")
            self.t_block = crc_threshold(pc, yc, self.alpha_fp, "block")
            if self.t_allow > self.t_block:
                self.t_allow = self.t_block
                self.note = "thresholds crossed; overlap resolved toward BLOCK"
        elif self.method == "ltt":
            self.t_allow = ltt_threshold(pc, yc, self.alpha_fn, self.delta, "allow")
            self.t_block = ltt_threshold(pc, yc, self.alpha_fp, self.delta, "block")
            if self.t_allow > self.t_block:
                self.t_allow = self.t_block
                self.note = "thresholds crossed; overlap resolved toward BLOCK"
        elif self.method == "conformal":
            self.qhat = conformal_quantile(pc, yc, self.alpha_fn, self.mondrian)
        elif self.method == "confidence":
            self.t_allow, self.t_block = 1 - self.conf, self.conf
        return self

    def transform(self, p):
        return self.cal.transform(np.asarray(p)) if self.cal is not None else np.asarray(p)

    def decide(self, p, mask=None, reasons=False):
        pc = self.transform(p)
        d = np.full(len(pc), "ABSTAIN", dtype=object)
        why = np.full(len(pc), "uncertain_band", dtype=object)
        if self.method in ("crc", "ltt", "confidence"):
            d[pc < self.t_allow] = "ALLOW"
            d[pc >= self.t_block] = "BLOCK"
        else:
            S = conformal_sets(pc, self.qhat)
            d[S[:, 0] & ~S[:, 1]] = "ALLOW"
            d[S[:, 1] & ~S[:, 0]] = "BLOCK"
            why[S[:, 0] & S[:, 1]] = "conformal_set_ambiguous"
            why[~S[:, 0] & ~S[:, 1]] = "conformal_set_empty_ood"
        why[d != "ABSTAIN"] = ""
        if mask is not None:
            none = np.asarray(mask)[:, :3].sum(1) == 0
            d[none] = "ABSTAIN"
            why[none] = "no_evidence_available"
        return (d, why, pc) if reasons else d


def risk_coverage_sweep(p, y, mask=None):
    from .metrics import selective_decisions
    rows = []
    for a in [0.005, 0.01, 0.02, 0.05]:
        rows.append({"alpha": a, **selective_decisions(y, SelectiveEngine("crc", a, a).fit(p, y).decide(p, mask))})
    return rows


def deep_ensemble(predict_fns):
    """Average of independently-seeded members + epistemic spread (std)."""
    def f(x):
        P = np.stack([fn(x) for fn in predict_fns])
        return P.mean(0), P.std(0)
    return f


def mc_dropout_predict(model_forward, x, n=20):
    import torch
    outs = []
    for _ in range(n):
        outs.append(model_forward(x, train_mode=True))
    P = np.stack(outs)
    return P.mean(0), P.std(0)
