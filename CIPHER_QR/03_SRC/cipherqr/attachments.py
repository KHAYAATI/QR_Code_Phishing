"""N21 — provenance-shortcut audit of attachment-feature corpora (new, v1.6).

CIC-Trap4Phish 2025 distributes per-format feature tables (Excel / Word / PDF / HTML attachments). They contain no QR image and
no URL, so they cannot enter Tracks A–C. N21 asks of them the question this project asks of every corpus first: can the classes
be told apart by how the files were PRODUCED instead of by what is malicious in them? The original file path is never a feature
(it names the class folder); it is used only to tag each row's provenance (generated vs collected, file extension).

Pre-registered rule (novelty_registry.csv): SUPPORTED (provenance shortcut) when >= 95% of one class comes from generated files
AND a size/shape-only probe reaches test AUC >= 0.95. A format that meets the rule is excluded from every detection claim and
its data contract records the failure; its near-perfect scores are reported as the evidence of the shortcut, never as results.
Splits are grouped by identical feature vectors (duplicates never cross splits); features and probes are chosen on validation.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT_RE = re.compile(r"(excel|word|pdf|html)_all_features", re.I)
GENERATED_RE = re.compile(r"generat|synthetic|faker", re.I)
SIZE_SHAPE = ("file_size", "sheet_count", "page_count", "max_rows", "max_cols", "total_cells", "non_empty_cells",
              "word_count", "paragraph_count", "line_count", "char_count", "num_pages", "num_images", "image_count")
PATH_COLS = ("file_path", "path", "filename", "file_name", "file")


def find_tables(root) -> dict:
    """{format: path} for the CIC-Trap4Phish feature tables in the raw zone (first file per format)."""
    names = {"excel": "Excel", "word": "Word", "pdf": "PDF", "html": "HTML"}
    d = Path(root) / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / "CIC_TRAP4PHISH"
    out = {}
    for p in (sorted(d.rglob("*.csv")) if d.exists() else []):
        m = FORMAT_RE.search(p.name)
        if m:
            out.setdefault(names[m.group(1).lower()], p)
    return out


def _labels(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int).values
    m = s.astype(str).str.lower().map(lambda v: 1 if v in ("1", "malicious", "phishing", "phish", "malware") else
                                      0 if v in ("0", "benign", "legitimate", "legit", "clean") else -1)
    return m.values


def provenance(paths: pd.Series) -> pd.DataFrame:
    p = paths.astype(str).str.replace("\\", "/", regex=False)
    folder = p.map(lambda x: "/".join(x.split("/")[-3:-1]))
    return pd.DataFrame({"folder": folder, "generated": p.str.contains(GENERATED_RE),
                         "ext": p.str.extract(r"\.([A-Za-z0-9]{1,6})$")[0].str.lower().fillna("")})


def _group_ids(X: pd.DataFrame) -> np.ndarray:
    rows = X.round(6).astype(str).agg("|".join, axis=1)
    return rows.map(lambda r: hashlib.sha1(r.encode()).hexdigest()).values


def grouped_split(groups, y, seed=42, fr=(0.6, 0.2, 0.2)):
    """Train / validation / test indices; every group (identical feature vector) falls in one split only."""
    from sklearn.model_selection import GroupShuffleSplit
    idx = np.arange(len(y))
    a, b = next(GroupShuffleSplit(1, test_size=fr[2], random_state=seed).split(idx, y, groups))
    tr_, va_ = next(GroupShuffleSplit(1, test_size=fr[1] / (fr[0] + fr[1]), random_state=seed + 1).split(a, y[a], groups[a]))
    return a[tr_], a[va_], b


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _boot_ci(y, p, n=200, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            v.append(_auc(y[i], p[i]))
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"), float("nan"))


def audit_table(df: pd.DataFrame, fmt: str, seed: int = 42, n_boot: int = 200):
    """Returns (probes, composition, summary) for one attachment format."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lab = next((c for c in df.columns if c.lower() in ("label", "class", "is_malicious", "target")), None)
    if lab is None:
        return pd.DataFrame(), pd.DataFrame(), {"status": "NOT_RUN", "reason": "no label column"}
    y = _labels(df[lab])
    keep = y >= 0
    df, y = df[keep].reset_index(drop=True), y[keep]
    pcol = next((c for c in df.columns if c.lower() in PATH_COLS), None)
    prov = provenance(df[pcol]) if pcol else pd.DataFrame({"folder": "", "generated": False, "ext": ""}, index=df.index)
    feats = [c for c in df.columns if c not in (lab, pcol) and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
    X = df[feats].astype(float).fillna(0.0)
    groups = _group_ids(X)
    tr, va, te = grouped_split(groups, y, seed)
    comp = []
    for c in (0, 1):
        m = y == c
        vc = prov.folder[m].value_counts()
        comp.append({"format": fmt, "label": c, "class": "malicious" if c else "benign", "n": int(m.sum()),
                     "generated_share": float(prov.generated[m].mean()), "top_folder": str(vc.index[0]) if len(vc) else "",
                     "top_folder_share": float(vc.iloc[0] / m.sum()) if len(vc) else float("nan"),
                     **{f"ext_{e}": float((prov.ext[m] == e).mean()) for e in sorted(set(prov.ext)) if e}})
    comp = pd.DataFrame(comp)

    def fit(cols, kind="hgb", yy=None):
        yy = y if yy is None else yy
        m = HistGradientBoostingClassifier(random_state=seed) if kind == "hgb" else \
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        m.fit(X.iloc[tr][cols], yy[tr])
        return m.predict_proba(X.iloc[va][cols])[:, 1], m.predict_proba(X.iloc[te][cols])[:, 1]

    rows = []

    def add(probe, cols, kind="hgb", note=""):
        pv, pt = fit(cols, kind)
        lo, hi = _boot_ci(y[te], pt, n_boot, seed)
        rows.append({"format": fmt, "probe": probe, "model": kind.upper(), "n_features": len(cols), "features": ", ".join(cols[:6]) +
                     (" …" if len(cols) > 6 else ""), "val_auc": _auc(y[va], pv), "test_auc": _auc(y[te], pt), "test_auc_lo": lo,
                     "test_auc_hi": hi, "note": note})
    add("all features", feats, "hgb")
    add("all features", feats, "lr")
    size = [c for c in feats if c.lower() in SIZE_SHAPE]
    if size:
        add("size & shape only", size, "hgb", "no content feature: how big / how laid out the file is")
    macro = [c for c in feats if c.lower().startswith("macro") or c.lower() in ("has_macro",) or c.lower().endswith("_api")]
    if macro:
        add("macro & API only", macro, "hgb")
    best, best_v = None, -1.0
    for c in feats:
        v = _auc(y[va], X.iloc[va][c].values)
        v = max(v, 1 - v)
        if v > best_v:
            best, best_v = c, v
    if best is not None:
        add("best single feature (chosen on validation)", [best], "hgb", best)
    perm_v, perm_t = [], []
    for k in range(5):
        pv, pt = fit(feats, "hgb", np.random.default_rng(seed + k).permutation(y))
        perm_v.append(_auc(y[va], pv))
        perm_t.append(_auc(y[te], pt))
    rows.append({"format": fmt, "probe": "all features, permuted training labels (mean of 5)", "model": "HGB", "n_features": len(feats),
                 "features": "", "val_auc": float(np.mean(perm_v)), "test_auc": float(np.mean(perm_t)),
                 "test_auc_lo": float(np.min(perm_t)), "test_auc_hi": float(np.max(perm_t)), "note": "sanity: ~0.5 (lo/hi = min/max of 5)"})
    probes = pd.DataFrame(rows)
    gen = comp.set_index("class").generated_share
    gen_max_class = str(gen.idxmax()) if len(gen) else ""
    size_auc = float(probes.loc[probes.probe == "size & shape only", "test_auc"].max()) if size else float("nan")
    single_auc = float(probes.loc[probes.probe.str.startswith("best single"), "test_auc"].max())
    shortcut = bool(len(gen) and gen.max() >= 0.95 and ((size and size_auc >= 0.95) or (not size and single_auc >= 0.95)))
    summ = {"status": "COMPLETED", "format": fmt, "n": int(len(y)), "n_features": len(feats), "n_duplicate_groups": int(len(set(groups))),
            "split_sizes": {"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te))},
            "generated_share_by_class": {k: float(v) for k, v in gen.items()}, "most_generated_class": gen_max_class,
            "test_auc_all_features": float(probes.loc[(probes.probe == "all features") & (probes.model == "HGB"), "test_auc"].iloc[0]),
            "test_auc_size_shape_only": size_auc, "best_single_feature": best, "test_auc_best_single_feature": single_auc,
            "test_auc_permuted_labels": float(probes.iloc[-1].test_auc),
            "verdict": ("SUPPORTED (provenance shortcut: " + f"{100 * gen.max():.0f}% of {gen_max_class} files generated; "
                        f"size/shape-only test AUC {size_auc:.4f}; excluded from detection claims)") if shortcut else
                       "NOT_SUPPORTED (no provenance shortcut by the pre-registered rule; usable with the usual controls)",
            "usable_for_detection_claims": not shortcut}
    return probes, comp, summ


def run(root, seed: int = 42, n_boot: int = 200) -> dict:
    root = Path(root)
    R = root / "07_RESULTS" / "attachments"
    R.mkdir(parents=True, exist_ok=True)
    for f in ("n21_provenance_shortcut_probes.csv", "n21_class_composition.csv", "n21_summary.json"):
        (R / f).unlink(missing_ok=True)
    tables = find_tables(root)
    if not tables:
        out = {"status": "NOT_RUN", "reason": "no CIC-Trap4Phish feature table (e.g. Excel_All_Features.csv) in DATA_INBOX, next to "
                                              "the notebook or in Downloads"}
        (R / "n21_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    probes, comps, per = [], [], {}
    for fmt, p in tables.items():
        df = pd.read_csv(p, low_memory=False)
        pr, co, su = audit_table(df, fmt, seed, n_boot)
        su["source_file"] = p.name
        per[fmt] = su
        probes.append(pr)
        comps.append(co)
    probes = pd.concat(probes, ignore_index=True) if probes else pd.DataFrame()
    comps = pd.concat(comps, ignore_index=True) if comps else pd.DataFrame()
    probes.to_csv(R / "n21_provenance_shortcut_probes.csv", index=False)
    comps.to_csv(R / "n21_class_composition.csv", index=False)
    ok = [s for s in per.values() if s.get("status") == "COMPLETED"]
    flagged = [s["format"] for s in ok if not s["usable_for_detection_claims"]]
    verdict = (f"SUPPORTED (provenance shortcut in {', '.join(flagged)}: excluded from detection claims)" if flagged else
               "NOT_SUPPORTED (no provenance shortcut found)") if ok else "NOT_RUN"
    out = {"status": "COMPLETED" if ok else "NOT_RUN", "formats_audited": list(per), "formats_excluded": flagged,
           "verdict": verdict, "per_format": per}
    (R / "n21_summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    c = root / "01_DATA_LAKE" / "14_CONTRACTS"
    c.mkdir(parents=True, exist_ok=True)
    (c / "n21_attachment_contracts.json").write_text(json.dumps(
        [{"layer": f"raw:D01:{fmt}", "check": "class_provenance_balanced", "critical": True,
          "status": "FAIL" if not s.get("usable_for_detection_claims", True) else "PASS",
          "observed": s.get("generated_share_by_class"), "expected": "no class drawn >= 95% from generated files"}
         for fmt, s in per.items()], indent=1), encoding="utf-8")
    return out
