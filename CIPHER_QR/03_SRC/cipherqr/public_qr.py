"""v1.9 — E36: public QR-image datasets as independent real-QR tests.

D15  Galadima (2025), Mendeley Data doi:10.17632/cmhh7744sp.1 — 500 malicious + 500 benign QR images (330x330 PNG).
D16  samahsadiq (Kaggle), Multi-version Benign & Malicious QR codes — the same 100 URLs (50 + 50) in folders for QR
     versions 2, 6, 7, 10, 20, 30 and 40 (700 images). The codes hold the text of a pandas Series ('<index>    <url>\nName:
     url, dtype: object'), not the bare URL: the loader unwraps it and marks URLs that pandas shortened with '...'. That text
     does not fit in version 2, so the 'version_2' codes are version 4-5: the measured version is kept beside the folder.

Pre-registered on 2026-12-17, before the first run that contains these data:
  H36a shortcut audit. Can the class be told from how the code was rendered, which says nothing about what the URL does:
       QR version, error-correction level, image side in pixels, share of dark modules? Out-of-fold AUROC of a logistic
       model and of a gradient-boosting model on these properties alone; folds are whole URLs, so one URL is never in two
       folds. The dataset is LABEL_LEAKY when either AUROC is >= 0.70 with the lower end of its 95 % grouped-bootstrap
       interval >= 0.60; NO_LEAK_DETECTED otherwise. The payload length is reported beside them (single-property AUROC)
       but is not part of the verdict: it is a property of the URL itself.
  H36b transfer. The Track B detector was trained on label-independent renders of other URLs. It scores these images
       made by other people, with full evidence (image and decoded payload) and with the image alone. The verdict is taken
       on the codes whose registrable domain never occurs in development: TRANSFERS when the full-evidence AUROC of the
       seed ensemble is >= 0.80 with the lower end of its 95 % CI >= 0.70; NOT_SUPPORTED otherwise.
  A code whose exact URL occurs in development is removed before any metric. Payloads are decoded offline and are never
  opened or resolved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LEAK_AUC, LEAK_LO = 0.70, 0.60
TRANSFER_AUC, TRANSFER_LO = 0.80, 0.70
NAMES = {"D15": "D15 Galadima 2025 (1,000 QR images)", "D16": "D16 multi-version QR (700 images)"}


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    ok = ~np.isnan(p)
    if ok.sum() < 4 or len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], p[ok]))


def _ci(y, p, groups, n_iter=500, seed=0):
    """AUROC with a 95 % bootstrap interval that resamples whole groups (URLs)."""
    from .stats import grouped_bootstrap_ci
    y, p, g = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(groups)
    ok = ~np.isnan(p)
    if ok.sum() < 4 or len(np.unique(y[ok])) < 2:
        return {"auc": np.nan, "lo": np.nan, "hi": np.nan, "n": int(ok.sum()), "n_groups": int(len(np.unique(g[ok])))}
    from sklearn.metrics import roc_auc_score
    point = float(roc_auc_score(y[ok], p[ok]))
    out = {"auc": point, "lo": np.nan, "hi": np.nan, "n": int(ok.sum()), "n_groups": int(len(np.unique(g[ok])))}
    if n_iter:
        try:
            r = grouped_bootstrap_ci(roc_auc_score, y[ok], p[ok], g[ok], n_iter=n_iter, seed=seed)
            out.update(lo=r["lo"], hi=r["hi"])
        except (ValueError, IndexError):
            pass
    return out


def _groups(df):
    """One group per URL (canonical form); a code that could not be decoded is its own group."""
    g = df.canonical_url_sha256.astype(object).where(df.canonical_url_sha256.notna(), "img:" + df.sample_id.astype(str))
    return g.values


def nuisance_table(df, X, extra) -> pd.DataFrame:
    """Rendering properties of the code and of its image: they carry no information about what the URL does."""
    ecc = df.qr_ecc.astype(str).str.upper().str.strip().str[:1]
    ver = pd.to_numeric(df.qr_version, errors="coerce")
    out = pd.DataFrame({
        "qr_version": ver.fillna(ver.median() if ver.notna().any() else 0).values,
        "qr_version_missing": ver.isna().astype(float).values,
        "image_side_px": pd.to_numeric(extra["image_side_px"], errors="coerce").fillna(0).values,
        "dark_share": 1.0 - X.reshape(len(X), -1).mean(1) / 255.0 if len(X) else np.zeros(0),
    })
    for e in "LMQH":
        out[f"ecc_{e}"] = (ecc == e).astype(float).values
    return out


def _oof(F, y, groups, make, k=5):
    from sklearn.model_selection import GroupKFold
    p = np.full(len(y), np.nan)
    ng = len(np.unique(groups))
    if ng < 4 or len(np.unique(y)) < 2:
        return p
    for tr, te in GroupKFold(n_splits=min(k, ng)).split(F, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        p[te] = make().fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
    return p


def shortcut_audit(df, X, extra, seed=0, n_iter=500):
    """H36a. Returns (per-model rows, single-property rows)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = nuisance_table(df, X, extra)
    y, g = df.harmonized_label.astype(int).values, _groups(df)
    F = T.values.astype(float)
    models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)}
    rows = [{"model": m, "properties": ", ".join(T.columns), **_ci(y, _oof(F, y, g, mk), g, n_iter, seed)} for m, mk in models.items()]
    single = []
    content = pd.DataFrame({"payload_length": df.payload.fillna("").astype(str).str.len().values})
    for kind, tab in (("rendering (H36a)", T), ("content (not in H36a)", content)):
        for c in tab.columns:
            if tab[c].nunique() < 2:
                continue
            a = _auc(y, tab[c].values)
            single.append({"property": c, "kind": kind, "auroc": a, "separability": max(a, 1 - a) if a == a else np.nan,
                           "mean_benign": float(tab[c][y == 0].mean()), "mean_malicious": float(tab[c][y == 1].mean())})
    return rows, single


def run(st, *, dev_urls, dev_dom, ddict, vis_only, load_net, seeds, url_ref, device, out_dir: Path, fig_root: Path,
        dev_labels: dict | None = None, n_iter=500) -> dict:
    """E36 on every public QR-image set in st.public_qr. `load_net(seed)` returns the Track B network of that seed or None
    (never trains); `url_ref(payloads)` returns the E32 URL-only reference scores; `ddict(frame, images, ok)` builds the
    Track B input dictionary."""
    from . import leakage
    from .invariant import predict_ciml
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*"):
        if f.is_file():
            f.unlink()
    nets = {s: load_net(s) for s in seeds}
    nets = {s: n for s, n in nets.items() if n is not None}
    audit, single, overlap, transfer, per_version, summary = [], [], [], [], [], {}
    for did, (df, X, extra) in sorted((getattr(st, "public_qr", {}) or {}).items()):
        df = df.reset_index(drop=True).copy()
        extra = extra.reset_index(drop=True)
        leakage.add_domain_key(df)
        decoded = df.payload.notna().values
        seen_url = df.canonical_url_sha256.isin(dev_urls).values
        seen_dom = df.domain_key.isin(dev_dom).values & decoded
        overlap.append({"dataset": did, "n_images": len(df), "decoded": int(decoded.sum()), "decode_rate": float(decoded.mean()) if len(df) else np.nan,
                        "distinct_urls": int(df.canonical_url_sha256.nunique()), "url_seen_in_development": int(seen_url.sum()),
                        "domain_seen_in_development": int(seen_dom.sum()),
                        "label_disagrees_with_development": int(sum(1 for u, lab in zip(df.canonical_url_sha256, df.harmonized_label)
                                                                    if dev_labels and u in dev_labels and int(dev_labels[u]) != int(lab)))})
        a_rows, s_rows = shortcut_audit(df, X, extra, n_iter=n_iter)
        audit += [{"dataset": did, **r} for r in a_rows]
        single += [{"dataset": did, **r} for r in s_rows]
        leaky = any((r["auc"] >= LEAK_AUC) and (r["lo"] >= LEAK_LO) for r in a_rows if r["auc"] == r["auc"])
        keep = ~seen_url
        f = df[keep].reset_index(drop=True)
        x = X[keep]
        nominal = pd.to_numeric(extra["nominal_version"], errors="coerce").values[keep] if "nominal_version" in extra else np.full(len(f), np.nan)
        y = f.harmonized_label.astype(int).values
        g = _groups(f)
        frame = f.assign(payload=f.payload.fillna(""))
        d = ddict(frame, x, np.ones(len(f), bool))
        d["mask"] = np.array(d["mask"], np.float32, copy=True)
        d["mask"][~f.payload.notna().values, 1] = 0
        preds = {"full": [], "image_only": []}
        for s, net in nets.items():
            for ev, mo in (("full", None), ("image_only", vis_only)):
                p = predict_ciml(net, d, device, mask_override=mo)
                preds[ev].append(p)
                transfer.append({"dataset": did, "subset": "all", "evidence": ev, "seed": s, **_ci(y, p, g, n_iter=0)})
        ref = np.full(len(f), np.nan)
        dec = f.payload.notna().values
        if dec.any():
            ref[dec] = url_ref(f.payload.values[dec])
        disjoint = ~f.domain_key.isin(dev_dom).values & dec
        verdict_b, ens = "NOT_RUN (no Track B network could be loaded)", {}
        for subset, m in (("all", np.ones(len(f), bool)), ("domain_disjoint", disjoint)):
            for ev in preds:
                if preds[ev]:
                    pe = np.mean(preds[ev], axis=0)
                    r = _ci(y[m], pe[m], g[m], n_iter)
                    ens[(subset, ev)] = r
                    transfer.append({"dataset": did, "subset": subset, "evidence": ev, "seed": "ensemble", **r})
            transfer.append({"dataset": did, "subset": subset, "evidence": "url_only_reference", "seed": "E32",
                             **_ci(y[m & dec], ref[m & dec], g[m & dec], n_iter)})
            if did == "D16" and preds["full"]:
                ver = nominal if np.isfinite(nominal).any() else pd.to_numeric(f.qr_version, errors="coerce").values
                act = pd.to_numeric(f.qr_version, errors="coerce").values
                for v in sorted(set(ver[m & np.isfinite(ver)])):
                    mv = m & (ver == v)
                    for ev in preds:
                        per_version.append({"dataset": did, "subset": subset, "qr_version": int(v), "evidence": ev,
                                            "measured_versions": ",".join(str(int(a)) for a in sorted(set(act[mv & np.isfinite(act)]))),
                                            "auc": _auc(y[mv], np.mean(preds[ev], axis=0)[mv]), "n": int(mv.sum())})
        if preds["full"]:
            r = ens.get(("domain_disjoint", "full"), {})
            ok = r.get("auc") == r.get("auc") and r.get("auc") is not None
            verdict_b = ("TRANSFERS" if ok and r["auc"] >= TRANSFER_AUC and r["lo"] >= TRANSFER_LO else
                         "NOT_SUPPORTED" if ok else "NOT_RUN (too few domain-disjoint codes with both classes)")
        summary[did] = {"name": NAMES.get(did, did), "n_images": int(len(df)), "n_evaluated": int(len(f)), "n_domain_disjoint": int(disjoint.sum()),
                        "decode_rate": float(decoded.mean()) if len(df) else None,
                        "H36a": "LABEL_LEAKY" if leaky else "NO_LEAK_DETECTED",
                        "H36a_best_auc": max((r["auc"] for r in a_rows if r["auc"] == r["auc"]), default=None),
                        "H36b": verdict_b, "seeds_used": sorted(nets),
                        "full_auc_all": ens.get(("all", "full"), {}).get("auc"), "image_only_auc_all": ens.get(("all", "image_only"), {}).get("auc"),
                        "full_auc_domain_disjoint": ens.get(("domain_disjoint", "full"), {}).get("auc"),
                        "full_auc_domain_disjoint_ci": [ens.get(("domain_disjoint", "full"), {}).get("lo"), ens.get(("domain_disjoint", "full"), {}).get("hi")]}
    pd.DataFrame(overlap).to_csv(out_dir / "overlap.csv", index=False)
    pd.DataFrame(audit).to_csv(out_dir / "shortcut_audit_models.csv", index=False)
    pd.DataFrame(single).to_csv(out_dir / "shortcut_audit_single_property.csv", index=False)
    tr = pd.DataFrame(transfer)
    tr.to_csv(out_dir / "transfer.csv", index=False)
    pd.DataFrame(per_version).to_csv(out_dir / "per_version.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({"preregistered": {"leak_auc": LEAK_AUC, "leak_ci_lo": LEAK_LO,
                                                                       "transfer_auc": TRANSFER_AUC, "transfer_ci_lo": TRANSFER_LO},
                                                      "datasets": summary}, indent=1, default=float), encoding="utf-8")
    _summary_table(out_dir, summary, audit, tr)
    try:
        figure(out_dir, fig_root)
    except Exception as e:
        print(f"[E36] figure not drawn ({type(e).__name__}: {e})")
    return {"datasets": summary}


def _summary_table(out_dir, summary, audit, tr):
    rows = []
    for did, s in summary.items():
        au = [r for r in audit if r["dataset"] == did]
        e = tr[(tr.dataset == did) & (tr.seed.astype(str) == "ensemble")] if len(tr) else tr

        def fmt(sub, ev):
            r = e[(e.subset == sub) & (e.evidence == ev)] if len(e) else e
            if not len(r) or r.auc.iloc[0] != r.auc.iloc[0]:
                return ""
            return f"{r.auc.iloc[0]:.3f} [{r.lo.iloc[0]:.3f}, {r.hi.iloc[0]:.3f}]"
        u = tr[(tr.dataset == did) & (tr.evidence == "url_only_reference") & (tr.subset == "domain_disjoint")] if len(tr) else tr
        rows.append({"dataset": s["name"], "images": s["n_images"], "decoded": f"{s['decode_rate']:.1%}" if s["decode_rate"] is not None else "",
                     "evaluated (URL not in development)": s["n_evaluated"], "domain-disjoint": s["n_domain_disjoint"],
                     "shortcut AUROC, logistic": next((f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" for r in au if r["model"] == "logistic" and r["auc"] == r["auc"]), ""),
                     "shortcut AUROC, boosting": next((f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" for r in au if r["model"] == "gradient_boosting" and r["auc"] == r["auc"]), ""),
                     "H36a": s["H36a"],
                     "Track B full, domain-disjoint": fmt("domain_disjoint", "full"), "Track B image only, all": fmt("all", "image_only"),
                     "URL-only reference, domain-disjoint": (f"{u.auc.iloc[0]:.3f}" if len(u) and u.auc.iloc[0] == u.auc.iloc[0] else ""),
                     "H36b": s["H36b"]})
    pd.DataFrame(rows).to_csv(out_dir / "summary_table.csv", index=False)


def figure(out_dir, fig_root):
    """F61 — (a) rendering-shortcut audit, (b) transfer of the Track B detector, (c) D16 by version folder."""
    from matplotlib.lines import Line2D
    from .figures import BLUE, GREY, ORANGE, PURPLE, _panel, _save, plt
    a = pd.read_csv(Path(out_dir) / "shortcut_audit_models.csv")
    t = pd.read_csv(Path(out_dir) / "transfer.csv")
    v = pd.read_csv(Path(out_dir) / "per_version.csv")
    if not len(a):
        return None
    cols = {"full": BLUE, "image_only": ORANGE, "url_only_reference": GREY}
    labs = {"full": "Track B, full evidence", "image_only": "Track B, image only", "url_only_reference": "URL-only reference (E32)"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.0, 1.4, 1.0]})
    lows = []
    ds = sorted(a.dataset.unique())
    for i, (m, c, mk, lab) in enumerate((("logistic", BLUE, "o", "logistic"), ("gradient_boosting", ORANGE, "s", "boosting"))):
        r = a[a.model == m].set_index("dataset").reindex(ds)
        xs = np.arange(len(ds)) + (i - 0.5) * 0.28
        lo, hi = np.clip(np.nan_to_num(r.auc - r.lo), 0, None), np.clip(np.nan_to_num(r.hi - r.auc), 0, None)
        ax[0].errorbar(xs, r.auc, yerr=[lo, hi], fmt=mk, color=c, ms=4, capsize=2, lw=1, label=lab)
        lows += list((r.auc - lo).dropna())
    ax[0].axhline(LEAK_AUC, color=PURPLE, lw=0.8, ls="--")
    ax[0].set_xticks(range(len(ds)), ds)
    ax[0].set_xlim(-0.6, len(ds) - 0.4)
    ax[0].set_ylabel("AUROC, rendering properties only", fontsize=8)
    ax[0].set_title("Shortcut audit (H36a)", fontsize=8)
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.2)
    e = t[t.seed.astype(str).isin(["ensemble", "E32"])] if len(t) else t
    groups = [(d, s_) for d in ds for s_ in ("all", "domain_disjoint")]
    for j, ev in enumerate(("full", "image_only", "url_only_reference")):
        xs, ys, lo, hi = [], [], [], []
        for n, (d, s_) in enumerate(groups):
            r = e[(e.dataset == d) & (e.subset == s_) & (e.evidence == ev)] if len(e) else e
            if len(r) and r.auc.iloc[0] == r.auc.iloc[0]:
                xs.append(n + (j - 1) * 0.24)
                ys.append(r.auc.iloc[0])
                lo.append(max(0.0, np.nan_to_num(r.auc.iloc[0] - r.lo.iloc[0])))
                hi.append(max(0.0, np.nan_to_num(r.hi.iloc[0] - r.auc.iloc[0])))
        if xs:
            ax[1].errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=cols[ev], ms=3.5, capsize=2, lw=1)
            lows += [y - l for y, l in zip(ys, lo)]
    ax[1].axhline(TRANSFER_AUC, color=PURPLE, lw=0.8, ls="--")
    ax[1].set_xticks(range(len(groups)), [f"{d}\n{'all' if s_ == 'all' else 'unseen'}" for d, s_ in groups], fontsize=6.5)
    ax[1].set_xlim(-0.6, len(groups) - 0.4)
    ax[1].set_ylabel("AUROC, ensemble of seeds", fontsize=8)
    ax[1].set_title("Transfer of Track B (H36b)", fontsize=8)
    vv = v[v.subset == "all"] if len(v) else v
    for ev in ("full", "image_only"):
        r = vv[vv.evidence == ev].sort_values("qr_version") if len(vv) else vv
        if len(r):
            ax[2].plot(r.qr_version, r.auc, marker="o", ms=3.5, color=cols[ev], lw=1)
            lows += list(r.auc.dropna())
    ax[2].set_xlabel("version folder (same URLs)", fontsize=8)
    ax[2].set_ylabel("AUROC", fontsize=8)
    ax[2].set_title("D16 by version folder", fontsize=8)
    bottom = min(0.3, np.floor((min(lows) if lows else 0.3) * 10) / 10 - 0.05)
    for k, axx in enumerate(ax):
        axx.axhline(0.5, color=GREY, lw=0.8, ls=":")
        axx.set_ylim(max(0.0, bottom), 1.03)
        axx.tick_params(labelsize=7)
        axx.spines[["top", "right"]].set_visible(False)
        _panel(axx, "abc"[k])
    handles = [Line2D([], [], color=cols[k], marker="o", ms=3.5, lw=1, label=labs[k]) for k in cols] + \
        [Line2D([], [], color=PURPLE, lw=0.8, ls="--", label="pre-registered threshold"), Line2D([], [], color=GREY, lw=0.8, ls=":", label="chance")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    return _save(fig, fig_root, "F61_public_qr_datasets")
