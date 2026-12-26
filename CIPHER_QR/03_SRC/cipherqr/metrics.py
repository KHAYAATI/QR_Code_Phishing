"""Evaluation metrics: classification, calibration, selective prediction, counterfactual, prevalence."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as M


def _clip(p):
    return np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)


def threshold_at_fpr(y_dev, p_dev, target_fpr: float) -> float:
    """Operational threshold chosen on DEVELOPMENT data only."""
    y_dev, p_dev = np.asarray(y_dev), np.asarray(p_dev)
    neg = np.sort(p_dev[y_dev == 0])
    if not len(neg):
        return 0.5
    k = int(np.ceil((1 - target_fpr) * len(neg))) - 1
    return float(neg[min(max(k, 0), len(neg) - 1)]) + 1e-12


def classification(y, p, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    out = {
        "n": len(y), "pos_rate": float(y.mean()), "threshold": thr,
        "accuracy": M.accuracy_score(y, yh), "balanced_accuracy": M.balanced_accuracy_score(y, yh),
        "precision": M.precision_score(y, yh, zero_division=0), "recall": M.recall_score(y, yh, zero_division=0),
        "specificity": tn / max(tn + fp, 1), "f1": M.f1_score(y, yh, zero_division=0),
        "macro_f1": M.f1_score(y, yh, average="macro", zero_division=0),
        "weighted_f1": M.f1_score(y, yh, average="weighted", zero_division=0),
        "mcc": M.matthews_corrcoef(y, yh) if len(np.unique(yh)) > 1 else 0.0,
        "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = M.roc_auc_score(y, p)
        out["pr_auc"] = M.average_precision_score(y, p)
    out.update(calibration(y, p))
    return out


def recall_at_fixed_fpr(y_test, p_test, thr_from_dev: float) -> dict:
    c = classification(y_test, p_test, thr_from_dev)
    return {"threshold_dev": thr_from_dev, "achieved_fpr_test": c["fpr"], "recall_test": c["recall"]}


def ece(y, p, n_bins=15, adaptive=False) -> float:
    y, p = np.asarray(y), np.asarray(p, float)
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def calibration(y, p) -> dict:
    y = np.asarray(y)
    pc = _clip(p)
    return {"brier": float(np.mean((pc - y) ** 2)), "nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "ece": ece(y, pc), "ace": ece(y, pc, adaptive=True)}


def risk_coverage(y, p, confidence=None, loss="error"):
    """Risk-coverage curve. confidence defaults to max(p, 1-p)."""
    y, p = np.asarray(y), np.asarray(p, float)
    conf = np.maximum(p, 1 - p) if confidence is None else np.asarray(confidence)
    order = np.argsort(-conf, kind="stable")
    err = ((p >= 0.5).astype(int) != y).astype(float) if loss == "error" else ((p < 0.5) & (y == 1)).astype(float)
    e = err[order]
    cov = np.arange(1, len(y) + 1) / len(y)
    risk = np.cumsum(e) / np.arange(1, len(y) + 1)
    return cov, risk


def aurc(y, p, confidence=None) -> float:
    cov, risk = risk_coverage(y, p, confidence)
    return float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))


def coverage_at_risk(y, p, target, confidence=None) -> float:
    cov, risk = risk_coverage(y, p, confidence)
    ok = np.where(risk <= target)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def selective_decisions(y, decisions) -> dict:
    """decisions in {'ALLOW','BLOCK','ABSTAIN'}; ALLOW = predicted benign, BLOCK = predicted phishing."""
    y = np.asarray(y).astype(int)
    d = np.asarray(decisions)
    acc = d != "ABSTAIN"
    yh = (d == "BLOCK").astype(int)
    allow = d == "ALLOW"
    out = {"coverage": float(acc.mean()),
           "selective_risk": float((yh[acc] != y[acc]).mean()) if acc.any() else float("nan"),
           "missed_phish_per_scan": float(((d == "ALLOW") & (y == 1)).mean()),
           "false_block_per_scan": float(((d == "BLOCK") & (y == 0)).mean()),
           "fn_among_allowed": float((y[allow] == 1).mean()) if allow.any() else float("nan"),
           "fnr_overall": float(((d == "ALLOW") & (y == 1)).sum() / max((y == 1).sum(), 1)),
           "fpr_overall": float(((d == "BLOCK") & (y == 0)).sum() / max((y == 0).sum(), 1)),
           "abstain_rate_pos": float((d[y == 1] == "ABSTAIN").mean()) if (y == 1).any() else 0.0,
           "abstain_rate_neg": float((d[y == 0] == "ABSTAIN").mean()) if (y == 0).any() else 0.0,
           "n_allow": int(allow.sum()), "n_block": int((d == "BLOCK").sum()), "n_abstain": int((~acc).sum())}
    return out


def counterfactual_instability(p_orig, p_cf) -> dict:
    p_orig, p_cf = np.asarray(p_orig, float), np.asarray(p_cf, float)
    spread = float(np.mean(np.abs(p_orig - p_orig.mean()))) + 1e-9
    return {"CIS": float(np.mean(np.abs(p_orig - p_cf))),
            "CIS_rel": float(np.mean(np.abs(p_orig - p_cf))) / spread, "pred_spread": spread,
            "flip_rate": float(np.mean((p_orig >= 0.5) != (p_cf >= 0.5))),
            "confidence_instability": float(np.mean(np.abs(np.abs(p_orig - 0.5) - np.abs(p_cf - 0.5))))}


def prevalence_adjusted(tpr: float, fpr: float, prevalences=(0.0005, 0.001, 0.005, 0.01, 0.05)) -> list[dict]:
    """Simulated prevalence scenarios (clearly NOT observed prevalence)."""
    out = []
    for pi in prevalences:
        ppv = tpr * pi / max(tpr * pi + fpr * (1 - pi), 1e-12)
        out.append({"prevalence": pi, "ppv": ppv, "false_alerts_per_10k": fpr * (1 - pi) * 1e4,
                    "true_alerts_per_10k": tpr * pi * 1e4, "missed_per_10k": (1 - tpr) * pi * 1e4,
                    "scenario": "SIMULATED"})
    return out
