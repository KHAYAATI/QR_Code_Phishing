"""Novelty plugins: add a new research idea as ONE decorated function — it is executed by the pipeline,
tracked in the experiment registry, saved to 07_RESULTS/novelty_plugins/<id>.json and inserted into the
novelty registry with its hypothesis and rejection rule.

    from cipherqr.plugins import novelty

    @novelty("N10", "My idea", gap="...", hypothesis="...", reject_if="...", classification="Exploratory",
             decide=lambda res: res["delta_auc"] > 0.02)
    def my_idea(st):
        ...                      # use st.df, st.y, st.idx, st.X64, st.dark, st.preds, st.model_VisualCNN ...
        return {"delta_auc": 0.03}

Three executed plugins ship with the project (N7–N9). They were designed after the pilot showed that the QR
mask pattern is class-dependent on the Trad & Chehab corpus.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import novelty as NV

NOVELTY_PLUGINS: dict = {}


def novelty(nid, name, gap, hypothesis, reject_if, classification="Exploratory", closest_prior="", decide=None,
            after="stage_cfbench_shortcut"):
    def deco(fn):
        NOVELTY_PLUGINS[nid] = {"id": nid, "name": name, "gap": gap, "hypothesis": hypothesis, "reject_if": reject_if,
                                "classification": classification, "closest_prior": closest_prior, "fn": fn,
                                "decide": decide, "after": after}
        return fn
    return deco


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_plugins(st, only=None) -> dict:
    """Runs every registered plugin (or `only`), records status, upserts the novelty registry."""
    from .novelty import COLS
    out = {}
    reg_path = Path(st.cfg.root) / "00_RESEARCH" / "novelty_registry" / "novelty_registry.csv"
    for nid, p in NOVELTY_PLUGINS.items():
        if only and nid not in only:
            continue
        with st.reg.run(f"P_{nid}", resume=False) as r:
            res = _jsonable(p["fn"](st))
            res["profile"] = st.cfg.profile.name
            f = Path(st.cfg.root) / "07_RESULTS" / "novelty_plugins" / f"{nid}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(res, indent=2), encoding="utf-8")
            verdict = None
            if p["decide"] is not None:
                verdict = "SUPPORTED" if p["decide"](res) else "NOT_SUPPORTED"
            r["verdict"] = verdict
            out[nid] = {"result": res, "verdict": verdict}
            df = pd.read_csv(reg_path, dtype=str).fillna("") if reg_path.exists() else pd.DataFrame(columns=COLS)
            row = {"contribution_id": nid, "contribution_name": p["name"], "research_gap": p["gap"],
                   "closest_prior_work": p["closest_prior"], "proposed_difference": "novelty plugin (cipherqr.plugins)",
                   "hypothesis": p["hypothesis"], "rejection_condition": p["reject_if"], "classification": NV.novel_class(p["classification"]),
                   "implementation_status": "IMPLEMENTED", "validation_status": f"{verdict or 'COMPLETED'} [{st.cfg.profile.name}]",
                   "evidence_files": f"07_RESULTS/novelty_plugins/{nid}.json", "novelty_risk": NV.novelty_risk(p["classification"]),
                   "final_decision": ("KEEP" if verdict in (None, "SUPPORTED") else "REPORT_AS_NEGATIVE_OR_DROP") +
                   (" (pilot only)" if not st.cfg.profile.publication_grade else "")}
            df = pd.concat([df[df.contribution_id != nid], pd.DataFrame([row])], ignore_index=True)
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(reg_path, index=False)
    return out


def _vis(st, X):
    from .models import predict_torch
    return predict_torch(st.model_VisualCNN, X, device=st.cfg.device)


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _masks(st):
    if "qr_mask" not in st.df.columns or st.df.qr_mask.isna().all():
        raise RuntimeError("qr_mask unavailable: run stage_audit_split with re-encoding verification (N3) first")
    return st.df.qr_mask.values


@novelty("N7", "Mask-pattern shortcut audit and mask-balanced evaluation",
         gap="QR generators choose the mask by a data-dependent penalty, so the mask can leak class information; "
             "no quishing study controls it",
         hypothesis="visual AUC drops further when evaluation is balanced on mask pattern AND length",
         reject_if="mask-only AUC <= 0.55 or no AUC drop under mask balancing",
         classification="Core", closest_prior="ISO/IEC 18004 mask selection; shortcut-learning audits (Geirhos et al. 2020)",
         decide=lambda r: r["mask_only_auc"] > 0.55 and r["visualcnn_auc_mask_and_length_matched"] < r["visualcnn_auc_unmatched"] - 0.05)
def n7_mask_audit(st):
    from sklearn.linear_model import LogisticRegression
    y, tr, te = st.y, st.idx["train"], st.idx["test_internal"]
    mk = _masks(st)
    M = np.eye(9)[np.nan_to_num(mk, nan=8).astype(int)]
    p_mask = LogisticRegression(max_iter=1000).fit(M[tr], y[tr]).predict_proba(M[te])[:, 1]
    p_vis = _vis(st, st.X64[te])
    p_url = st.preds["char_tfidf|LogReg"]["test"]
    dist = pd.crosstab(pd.Series(mk[te], name="mask"), pd.Series(y[te], name="label"), normalize="columns").round(4)
    per_mask = {}
    for m in np.unique(mk[te][~np.isnan(mk[te])]):
        s = mk[te] == m
        if s.sum() > 30 and len(np.unique(y[te][s])) == 2:
            per_mask[int(m)] = {"n": int(s.sum()), "visualcnn_auc": _auc(y[te][s], p_vis[s]), "url_auc": _auc(y[te][s], p_url[s])}
    rng = np.random.default_rng(0)
    L = st.L[te]
    keep = []
    for (m, l), g in pd.DataFrame({"m": mk[te], "l": L, "y": y[te], "i": np.arange(len(te))}).groupby(["m", "l"]):
        i0, i1 = g.i[g.y == 0].values, g.i[g.y == 1].values
        k = min(len(i0), len(i1))
        if k:
            keep += list(rng.choice(i0, k, replace=False)) + list(rng.choice(i1, k, replace=False))
    keep = np.array(sorted(keep), int)
    return {"mask_only_auc": _auc(y[te], p_mask), "mask_distribution_by_label": dist.to_dict(),
            "per_mask_auc": per_mask, "visualcnn_auc_unmatched": _auc(y[te], p_vis),
            "n_mask_and_length_matched": int(len(keep)),
            "visualcnn_auc_mask_and_length_matched": _auc(y[te][keep], p_vis[keep]) if len(keep) > 30 else float("nan"),
            "url_auc_mask_and_length_matched": _auc(y[te][keep], p_url[keep]) if len(keep) > 30 else float("nan")}


@novelty("N8", "Mask-swap minimal counterfactual twins",
         gap="existing counterfactuals change many rendering factors at once (generator, version, style); the smallest "
             "semantic-preserving intervention inside the SAME generator is untested",
         hypothesis="changing only the mask pattern (same payload, generator, version, ECC, style) changes visual "
                    "decisions (flip rate > 10%)",
         reject_if="flip rate <= 10% and CIS <= 0.05",
         classification="Core", closest_prior="CF-QRBench (C1) multi-factor twins; counterfactual data augmentation",
         decide=lambda r: r["flip_rate"] > 0.10 or r["CIS"] > 0.05)
def n8_mask_swap_twins(st, n_max=600):
    import qrcode

    from .decoders import ZXingAdapter
    from .metrics import counterfactual_instability
    from .qrrender import RenderConfig, render, to_model_input
    y, te = st.y, st.idx["test_internal"]
    mk = _masks(st)
    rng = np.random.default_rng(42)
    sel = te[: min(len(te), n_max)]
    zx = st.decoders[0] if getattr(st, "decoders", None) else ZXingAdapter()
    cfg = RenderConfig(generator="matrix", module_px=4, border=4)
    ec = qrcode.constants.ERROR_CORRECT_L
    X_tw, par, new_mask, ok_dec = [], [], [], []
    for i in sel:
        if np.isnan(mk[i]):
            continue
        m_new = int(rng.choice([m for m in range(8) if m != int(mk[i])]))
        q = qrcode.QRCode(version=(st.dark.shape[1] - 17) // 4, error_correction=ec, border=0, mask_pattern=m_new)
        q.add_data(st.df.payload.values[i])
        q.make(fit=False)
        mat = np.array(q.get_matrix(), bool)
        img = render(mat, cfg)
        ok_dec.append(zx(img).payload == st.df.payload.values[i])
        X_tw.append(to_model_input(img)[None])
        par.append(i)
        new_mask.append(m_new)
    X_tw = np.stack(X_tw).astype(np.float32)
    par = np.array(par)
    p0, p1 = _vis(st, st.X64[par]), _vis(st, X_tw)
    ci = counterfactual_instability(p0, p1)
    return {**ci, "n_twins": int(len(par)), "twin_decode_exact_rate": float(np.mean(ok_dec)),
            "p_original": p0.round(5).tolist(), "p_swapped": p1.round(5).tolist(), "y": y[par].astype(int).tolist(),
            "auc_original": _auc(y[par], p0), "auc_mask_swapped": _auc(y[par], p1),
            "intervention": "mask only (payload, generator=python-qrcode, version, ECC, module size, colours fixed)"}


@novelty("N9", "Residual visual evidence after removing length and mask",
         gap="visual AUC mixes genuine visual evidence with structural channels (length, mask)",
         hypothesis="the visual score keeps AUC > 0.6 after regressing out log-length and mask (fitted on validation)",
         reject_if="residual AUC <= 0.6",
         classification="Supporting", closest_prior="partialling-out / residualisation in confounder analysis",
         decide=lambda r: r["residual_auc"] > 0.6)
def n9_residual_visual(st):
    from sklearn.linear_model import LinearRegression
    y, va, te = st.y, st.idx["validation"], st.idx["test_internal"]
    mk = np.nan_to_num(_masks(st), nan=8).astype(int)

    def Z(idx):
        return np.c_[np.log1p(st.L[idx]), np.eye(9)[mk[idx]]]

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    sv, stt = logit(_vis(st, st.X64[va])), logit(_vis(st, st.X64[te]))
    reg = LinearRegression().fit(Z(va), sv)
    resid = stt - reg.predict(Z(te))
    return {"visual_auc": _auc(y[te], stt), "residual_auc": _auc(y[te], resid),
            "r2_visual_score_explained_by_length_mask": float(reg.score(Z(te), stt)),
            "note": "residual = visual logit minus its linear prediction from log-length and mask (fit on validation)"}
