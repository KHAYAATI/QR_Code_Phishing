"""C2 — Visual Shortcut Learning Audit (VSLA), C9 — Conditional Visual Evidence Utility,
N1 — Payload-Length Leakage Probe (PLLP), N2 — Canonical Re-rendering Test (CRT).

Key idea: in a fixed-version QR, payload length is not hidden — it changes how much of the symbol
carries data versus fixed padding codewords (0xEC/0x11). A pixel model can therefore score
"length" rather than "phishing". The audit measures how much visual performance survives once
length, version and generator are controlled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def metadata_only_probe(meta_tr, ytr, meta_te, yte, names):
    """Shortcut probe: predicts the label from rendering metadata only (no security content)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(meta_tr, ytr)
    p = m.predict_proba(meta_te)[:, 1]
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(meta_tr, ytr)
    coef = dict(zip(names, lr[-1].coef_[0].round(3)))
    return {"auc": _auc(yte, p), "coef_std_lr": coef}, p


def length_only_probe(len_tr, ytr, len_te, yte):
    x_tr = np.log1p(np.asarray(len_tr, float))[:, None]
    x_te = np.log1p(np.asarray(len_te, float))[:, None]
    m = LogisticRegression().fit(x_tr, ytr)
    p = m.predict_proba(x_te)[:, 1]
    return {"auc": _auc(yte, p)}, p


def payload_length_leakage_probe(pix_tr, len_tr, pix_te, len_te):
    """N1. How much of the payload length can a linear read-out recover from pixels alone?
    High R^2 => the visual channel leaks length, so visual AUC must be interpreted conditionally."""
    m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(pix_tr, np.log1p(len_tr))
    pred = m.predict(pix_te)
    return {"r2_log_length": float(r2_score(np.log1p(len_te), pred)),
            "spearman": float(pd.Series(pred).corr(pd.Series(np.log1p(len_te)), method="spearman"))}, pred


def length_matched_indices(lengths, y, n_bins=10, seed=0):
    """Subsample so that the length distribution is identical across classes inside each quantile bin."""
    rng = np.random.default_rng(seed)
    lengths, y = np.asarray(lengths), np.asarray(y)
    bins = np.unique(np.quantile(lengths, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.digitize(lengths, bins[1:-1]), 0, len(bins) - 2)
    keep = []
    for k in np.unique(b):
        i0 = np.where((b == k) & (y == 0))[0]
        i1 = np.where((b == k) & (y == 1))[0]
        m = min(len(i0), len(i1))
        if m:
            keep += list(rng.choice(i0, m, replace=False)) + list(rng.choice(i1, m, replace=False))
    return np.sort(np.array(keep, int))


def exact_length_matched_indices(lengths, y, seed=0):
    """Stricter: match on exact payload length (removes any residual within-bin length signal)."""
    rng = np.random.default_rng(seed)
    lengths, y = np.asarray(lengths), np.asarray(y)
    keep = []
    for L in np.unique(lengths):
        i0 = np.where((lengths == L) & (y == 0))[0]
        i1 = np.where((lengths == L) & (y == 1))[0]
        m = min(len(i0), len(i1))
        if m:
            keep += list(rng.choice(i0, m, replace=False)) + list(rng.choice(i1, m, replace=False))
    return np.sort(np.array(keep, int))


def conditional_gap(y, p, strata) -> pd.DataFrame:
    """Performance inside strata (e.g. length bins, versions, generators)."""
    rows = []
    for s in pd.unique(strata):
        m = np.asarray(strata) == s
        if m.sum() > 20 and len(np.unique(np.asarray(y)[m])) == 2:
            rows.append({"stratum": s, "n": int(m.sum()), "auc": _auc(np.asarray(y)[m], np.asarray(p)[m])})
    return pd.DataFrame(rows)


def source_predictability(X, source_labels, seed=0) -> dict:
    """Can the corpus/generator be predicted from the input? (dataset-identity shortcut)."""
    from sklearn.model_selection import cross_val_predict
    if len(np.unique(source_labels)) < 2:
        return {"status": "NOT_APPLICABLE (single source)"}
    clf = LogisticRegression(max_iter=2000)
    pred = cross_val_predict(clf, X, source_labels, cv=3)
    return {"accuracy": float((pred == np.asarray(source_labels)).mean()),
            "chance": float(pd.Series(source_labels).value_counts(normalize=True).max())}


def conditional_visual_utility(y, p_payload, p_visual, groups, n_iter=500, seed=0) -> dict:
    """C9: does adding visual evidence improve over payload-only? Logit-stacked on held-out preds,
    evaluated with a grouped bootstrap (no information-theoretic claim beyond this estimate)."""
    from sklearn.model_selection import GroupKFold

    from .stats import paired_bootstrap_diff
    lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    Z1 = lo(p_payload)[:, None]
    Z2 = np.c_[lo(p_payload), lo(p_visual)]
    out1, out2 = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Z1, y, groups):
        out1[te] = LogisticRegression().fit(Z1[tr], y[tr]).predict_proba(Z1[te])[:, 1]
        out2[te] = LogisticRegression().fit(Z2[tr], y[tr]).predict_proba(Z2[te])[:, 1]
    d = paired_bootstrap_diff(roc_auc_score, np.asarray(y), out2, out1, groups, n_iter=n_iter, seed=seed)
    nll = lambda p: -np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
    return {"auc_payload": _auc(y, out1), "auc_payload_plus_visual": _auc(y, out2), "delta_auc": d,
            "delta_nll_bits": float((nll(out1) - nll(out2)) / np.log(2))}


def canonical_rerender_test(score_fn, payloads, mats_orig, decoders=None, cfg=None):
    """N2. Decode -> re-render with ONE canonical generator/config -> re-score.
    The score change isolates the rendering-dependent component of the decision."""
    from .qrrender import RenderConfig, make_qr, render, to_model_input
    cfg = cfg or RenderConfig(generator="segno", error="M", module_px=4, border=4)
    x_orig = np.stack([to_model_input(render(m, RenderConfig(generator="matrix"))) for m in mats_orig])
    x_can = np.stack([to_model_input(make_qr(p, cfg)[1]) for p in payloads])
    return score_fn(x_orig), score_fn(x_can)
