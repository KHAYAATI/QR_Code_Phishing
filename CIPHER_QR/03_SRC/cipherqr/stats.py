"""Statistical validation: grouped/paired bootstrap, McNemar, DeLong, permutation tests, Holm, effect sizes.

Resampling is done at the GROUP level (payload/domain/campaign) so that correlated renders of one
payload are never treated as independent observations.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from sklearn.metrics import roc_auc_score


def _group_index(groups):
    """Row indices of each group. v1.5: (i) a missing key (None/NaN, e.g. a QR payload that is not a URL has no domain)
    becomes its own singleton group instead of raising "'<' not supported between 'NoneType' and 'str'" in np.unique;
    (ii) O(n log n) via one argsort instead of one np.where per group (was O(groups x n): minutes on 80k external URLs)."""
    g = np.asarray(groups, dtype=object).ravel()
    keys = np.empty(len(g), dtype=object)
    for i, x in enumerate(g):
        missing = x is None or (isinstance(x, float) and x != x) or (isinstance(x, str) and x == "")
        keys[i] = f"\x00row{i}" if missing else str(x)
    uniq, inv = np.unique(keys.astype(str), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.cumsum(np.bincount(inv, minlength=len(uniq)))[:-1]
    return np.split(order, bounds)


def grouped_bootstrap_ci(metric, y, p, groups, n_iter=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    members = _group_index(groups)
    vals = []
    for _ in range(n_iter):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        try:
            vals.append(metric(y[idx], p[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals)
    return {"point": float(metric(y, p)), "lo": float(np.quantile(vals, alpha / 2)),
            "hi": float(np.quantile(vals, 1 - alpha / 2)), "n_groups": len(members), "n_iter": len(vals)}


def paired_bootstrap_diff(metric, y, pa, pb, groups, n_iter=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    members = _group_index(groups)
    d = []
    for _ in range(n_iter):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        try:
            d.append(metric(y[idx], pa[idx]) - metric(y[idx], pb[idx]))
        except ValueError:
            continue
    d = np.asarray(d)
    point = metric(y, pa) - metric(y, pb)
    p_two = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(point), "lo": float(np.quantile(d, alpha / 2)), "hi": float(np.quantile(d, 1 - alpha / 2)),
            "p_bootstrap": float(min(p_two, 1.0))}


def mcnemar(y, yha, yhb):
    a = (yha == y)
    b = (yhb == y)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "stat": 0.0, "p": 1.0}
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = st.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 < 25 else 1 - st.chi2.cdf(stat, 1)
    return {"n01": n01, "n10": n10, "stat": float(stat), "p": float(p)}


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, pa, pb):
    """Fast DeLong test for two correlated AUCs (assumes independent samples)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    y = y[order]
    preds = np.vstack([np.asarray(pa)[order], np.asarray(pb)[order]])
    m = int(y.sum())
    n = len(y) - m
    tx, ty, tz = [], [], []
    for r in preds:
        tx.append(_midrank(r[:m]))
        ty.append(_midrank(r[m:]))
        tz.append(_midrank(r))
    tx, ty, tz = map(np.array, (tx, ty, tz))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(2 * st.norm.sf(abs(z)))}


def label_permutation_test(fit_predict, X, y, groups=None, n_perm=20, seed=0, metric=roc_auc_score):
    """Refits a model on permuted labels; a real signal must beat the permutation null."""
    rng = np.random.default_rng(seed)
    obs = metric(*fit_predict(X, y))
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        if groups is not None:
            g = np.asarray(groups)
            ug = np.unique(g)
            lab = {k: v for k, v in zip(ug, rng.permutation([y[g == k][0] for k in ug]))}
            yp = np.array([lab[k] for k in g])
        else:
            yp = rng.permutation(y)
        null.append(metric(*fit_predict(X, yp)))
    null = np.asarray(null)
    return {"observed": float(obs), "null_mean": float(null.mean()), "null_std": float(null.std()),
            "p": float((1 + (null >= obs).sum()) / (1 + len(null)))}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def cohens_h(p1, p2):
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def seed_variability(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n_seeds": len(v),
            "min": float(v.min()), "max": float(v.max())}
