"""Supporting contributions: robustness (§22), C10 availability-bias audit, C11 risk decomposition,
C14 distillation, C16 evidence-trace faithfulness, C17 drift monitoring, N4 payload-type routing gate,
and per-prediction evidence reports. All corruption severities are fixed and label-independent."""
from __future__ import annotations

import json
import time

import cv2
import numpy as np

SEVERITIES = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0}


def corrupt(img: np.ndarray, kind: str, sev: int, seed: int = 0) -> np.ndarray:
    s = SEVERITIES[sev]
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    if kind == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), 0.3 + 2.5 * s)
    if kind == "motion_blur":
        k = max(3, int(3 + 12 * s)) | 1
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        return cv2.filter2D(img, -1, ker)
    if kind == "jpeg":
        _, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(90 - 80 * s)])
        return cv2.imdecode(b, cv2.IMREAD_UNCHANGED if img.ndim == 2 else cv2.IMREAD_COLOR)
    if kind == "downscale":
        f = 1 - 0.8 * s
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "rotation":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 35 * s, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255) if img.ndim == 3 else 255)
    if kind == "perspective":
        d = 0.25 * s
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * d, h * d * .5], [w * (1 - d * .3), 0], [w, h], [0, h * (1 - d * .4)]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255) if img.ndim == 3 else 255)
    if kind == "illumination":
        g = np.linspace(1 - .7 * s, 1, w, dtype=np.float32)[None, :]
        g = g[..., None] if img.ndim == 3 else g
        return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    if kind == "contrast":
        a = 1 - 0.85 * s
        return cv2.convertScaleAbs(img, alpha=a, beta=127 * (1 - a))
    if kind == "occlusion":
        out = img.copy()
        oh, ow = int(h * .35 * s), int(w * .35 * s)
        y0, x0 = rng.integers(0, max(h - oh, 1)), rng.integers(0, max(w - ow, 1))
        out[y0:y0 + oh, x0:x0 + ow] = 127
        return out
    if kind == "print_scan":
        x = corrupt(img, "gaussian_blur", max(1, sev - 1), seed)
        x = corrupt(x, "contrast", max(1, sev - 1), seed)
        noise = rng.normal(0, 18 * s, x.shape)
        x = np.clip(x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return corrupt(x, "jpeg", sev, seed)
    raise ValueError(kind)


CORRUPTIONS = ["gaussian_blur", "motion_blur", "jpeg", "downscale", "rotation", "perspective", "illumination",
               "contrast", "occlusion", "print_scan"]


def availability_bias_audit(mask, y, source=None) -> dict:
    """Can availability patterns alone predict the label or source? (natural vs artificial masking)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    X = np.asarray(mask, float)
    out = {"n_patterns": int(len(np.unique(X, axis=0)))}
    if len(np.unique(X, axis=0)) < 2 or len(np.unique(y)) < 2:
        out["availability_only_auc"] = 0.5
        out["status"] = "degenerate (single availability pattern)"
        return out
    p = cross_val_predict(LogisticRegression(), X, y, cv=3, method="predict_proba")[:, 1]
    out["availability_only_auc"] = float(roc_auc_score(y, p))
    return out


def risk_decomposition(p_members: np.ndarray, rel: np.ndarray, q_img: np.ndarray, ood_score: np.ndarray,
                       contradiction: np.ndarray) -> dict:
    """Separates uncertainty sources (each in [0,1]):
    acquisition (image quality), extraction (1-decoder reliability), model (epistemic: ensemble spread;
    aleatoric: mean entropy), shift (OOD score), contradiction (graph)."""
    P = np.clip(p_members, 1e-6, 1 - 1e-6)
    pm = P.mean(0)
    H = lambda p: -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    total = H(pm)
    aleatoric = H(P).mean(0)
    return {"total": total, "aleatoric": aleatoric, "epistemic": np.clip(total - aleatoric, 0, None),
            "acquisition": 1 - np.clip(q_img, 0, 1), "extraction": 1 - np.clip(rel, 0, 1),
            "shift": np.clip(ood_score, 0, 1), "contradiction": np.clip(contradiction, 0, 1)}


def mahalanobis_ood(emb_train, emb):
    mu = emb_train.mean(0)
    cov = np.cov(emb_train.T) + 1e-3 * np.eye(emb_train.shape[1])
    inv = np.linalg.inv(cov)
    d = np.einsum("ij,jk,ik->i", emb - mu, inv, emb - mu)
    ref = np.einsum("ij,jk,ik->i", emb_train - mu, inv, emb_train - mu)
    return (d[:, None] > ref[None, :]).mean(1)


def distill(teacher_p_train, X_train, X_eval, kind="logreg"):
    """Fit a compact student to the teacher's soft labels (binary cross-entropy on soft targets)."""
    import torch
    import torch.nn as nn
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(np.clip(teacher_p_train, 1e-4, 1 - 1e-4), dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    net = nn.Linear(Xt.shape[1], 1) if kind == "logreg" else nn.Sequential(nn.Linear(Xt.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(300):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net((Xt - mu) / sd).squeeze(-1), yt).backward()
        opt.step()
    with torch.no_grad():
        t = time.perf_counter()
        p = torch.sigmoid(net((torch.tensor(X_eval, dtype=torch.float32) - mu) / sd).squeeze(-1)).numpy()
        lat = (time.perf_counter() - t) * 1e3 / max(len(X_eval), 1)
    n_params = sum(p_.numel() for p_ in net.parameters())
    return p, {"params": int(n_params), "latency_ms_per_sample": lat, "size_kb": n_params * 4 / 1024}


def deletion_faithfulness(predict_with_mask, attributions: np.ndarray, base_mask: np.ndarray) -> dict:
    """Remove modalities in order of claimed importance; a faithful attribution yields a steeper drop
    in confidence than a random order (reported as the AUC of the deletion curve vs random)."""
    n, k = attributions.shape
    p0 = predict_with_mask(base_mask)
    conf0 = np.abs(p0 - 0.5)
    rng = np.random.default_rng(0)
    order_att = np.argsort(-attributions, 1)
    order_rnd = np.stack([rng.permutation(k) for _ in range(n)])

    def curve(order):
        m = base_mask.copy()
        out = [conf0.mean()]
        for step in range(k):
            m = m.copy()
            m[np.arange(n), order[:, step]] = 0
            out.append(np.abs(predict_with_mask(m) - 0.5).mean())
        return np.array(out)
    ca, cr = curve(order_att), curve(order_rnd)
    return {"deletion_auc_attr": float(ca.mean()), "deletion_auc_random": float(cr.mean()),
            "faithful": bool(ca.mean() < cr.mean()), "curve_attr": ca.tolist(), "curve_random": cr.tolist()}


def modality_attribution(predict_with_mask, base_mask: np.ndarray) -> np.ndarray:
    """Leave-one-modality-out attribution |p(all) - p(all \\ m)|."""
    p0 = predict_with_mask(base_mask)
    att = []
    for j in range(3):
        m = base_mask.copy()
        m[:, j] = 0
        att.append(np.abs(p0 - predict_with_mask(m)))
    return np.stack(att, 1)


def psi(ref, cur, bins=10):
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    a = np.histogram(ref, q)[0] / len(ref) + 1e-6
    b = np.histogram(np.clip(cur, q[0], q[-1]), q)[0] / len(cur) + 1e-6
    return float(np.sum((b - a) * np.log(b / a)))


def drift_report(ref: dict, cur: dict) -> dict:
    """PSI per monitored signal (score, uncertainty, availability). Monitoring only: never retrains on
    unverified pseudo-labels."""
    out = {k: psi(np.asarray(ref[k]), np.asarray(cur[k])) for k in ref if k in cur}
    out["alarm"] = {k: v > 0.25 for k, v in out.items() if isinstance(v, float)}
    return out


def route_payload(ptype: str) -> str:
    """Non-URL payloads are not forced into the phishing/benign decision."""
    if ptype == "URL":
        return "URL_PIPELINE"
    if ptype in ("WIFI", "TEL", "SMS", "MAILTO", "GEO", "VCARD"):
        return "UNSUPPORTED_PAYLOAD"
    if ptype in ("CRYPTO", "UPI", "EPC_PAYMENT"):
        return "PAYMENT_REVIEW"
    if ptype == "EMPTY":
        return "NO_PAYLOAD"
    return "TEXT_REVIEW"


def evidence_report(sample_id, mask, rel, p_raw, p_cal, decision, reason, trace, model_version, latency_ms,
                    contradictions=None, payload_type=None) -> dict:
    names = ["image", "payload", "context"]
    return {"sample_id": sample_id, "available_evidence": [n for n, m in zip(names, mask) if m],
            "missing_evidence": [n for n, m in zip(names, mask) if not m], "evidence_reliability": rel,
            "payload_type": payload_type, "route": route_payload(payload_type) if payload_type else None,
            "phishing_probability_raw": float(p_raw), "phishing_probability_calibrated": float(p_cal),
            "calibration_status": "calibrated_on_dedicated_split", "contradictions": contradictions or [],
            "acquisition_sequence": trace, "decision": decision, "abstention_reason": reason or None,
            "model_version": model_version, "decision_latency_ms": float(latency_ms),
            "note": "ALLOW = estimated risk below calibrated threshold; not a guarantee of safety. Payload not resolved."}


def dump_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
