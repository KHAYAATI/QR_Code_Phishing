"""Bronze -> Silver -> Gold harmonisation into one sample schema.

Missing metadata (campaign IDs, collection dates) is recorded as None/'UNKNOWN'.
File modification times are never used as collection dates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import ProvenanceStore, file_hash, safe_load_numpy_pickle, str_sha256, write_lineage
from .qrrender import RenderConfig, qr_version_from_size, render, trad_matrix_to_dark
from .registry import get
from .urlutils import canonicalize, payload_type, registrable_domain

PREPROC_VERSION = "hv1.0"
SAMPLE_COLUMNS = [
    "sample_id", "source_dataset", "source_record_id", "source_file_sha256", "parent_sample_id", "payload",
    "payload_sha256", "payload_type", "image_ref", "image_sha256", "canonical_url", "canonical_url_sha256",
    "registrable_domain", "original_label", "harmonized_label", "label_confidence", "collection_timestamp",
    "timestamp_source", "campaign_id", "campaign_id_source", "generator_id", "template_id", "transformation_id",
    "qr_version", "qr_ecc", "modality_availability", "context_text", "language", "real_or_synthetic",
    "assigned_split", "preprocessing_version", "lineage_id",
]
LABELS = {0: "benign", 1: "phishing", 2: "other_malicious", 3: "unsupported_payload", 4: "unknown"}


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    for c in SAMPLE_COLUMNS:
        if c not in df.columns:
            df[c] = None
    is_url = df["payload_type"].eq("URL") & df["payload"].notna()
    df.loc[is_url, "canonical_url"] = df.loc[is_url, "payload"].map(canonicalize)
    df.loc[is_url, "registrable_domain"] = df.loc[is_url, "payload"].map(registrable_domain)
    df["canonical_url_sha256"] = df["canonical_url"].map(lambda u: str_sha256(u) if isinstance(u, str) else None)
    df["payload_sha256"] = df["payload"].map(lambda u: str_sha256(u) if isinstance(u, str) else None)
    df["preprocessing_version"] = PREPROC_VERSION
    df["lineage_id"] = df["source_dataset"] + ":" + df["source_record_id"].astype(str)
    return df[SAMPLE_COLUMNS]


def load_trad_chehab(root: Path, decoders: list | None = None, limit: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """D03. Returns (samples, dark-module matrices). Payloads recovered by OFFLINE decoding only."""
    from .decoders import ZXingAdapter
    base = Path(root) / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / "TRAD_CHEHAB"
    xp, yp = next(base.rglob("qr_codes_29.pickle"), None), next(base.rglob("qr_codes_29_labels.pickle"), None)
    if xp is None or yp is None:
        from .provenance import safe_extract
        for z in base.rglob("QuishingDataset.zip"):
            safe_extract(z, base / "extracted")
        xp, yp = next(base.rglob("qr_codes_29.pickle"), None), next(base.rglob("qr_codes_29_labels.pickle"), None)
    if xp is None or yp is None:
        raise FileNotFoundError(f"D03 not found under {base}: run section 05 (acquisition) or place QuishingDataset.zip from "
                                "https://github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis "
                                "in that folder, then re-run this cell")
    X = safe_load_numpy_pickle(xp)
    y = np.asarray(safe_load_numpy_pickle(yp)).astype(int)
    if limit:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(X), size=min(limit, len(X)), replace=False))
    else:
        idx = np.arange(len(X))
    X, y = X[idx], y[idx]
    dark = np.stack([trad_matrix_to_dark(m) for m in X])
    zx = decoders[0] if decoders else ZXingAdapter()
    cfg = RenderConfig(generator="matrix", module_px=5, border=4)
    rows, xs = [], file_hash(xp)
    for i, (j, m) in enumerate(zip(idx, dark)):
        r = zx(render(m, cfg))
        rows.append({
            "sample_id": f"D03-{j:05d}", "source_dataset": "D03", "source_record_id": int(j), "source_file_sha256": xs,
            "payload": r.payload if r.success else None, "payload_type": r.payload_type if r.success else "EMPTY",
            "image_ref": f"trad_dark.npy[{i}]", "image_sha256": str_sha256(m.tobytes().hex()),
            "original_label": int(y[i]), "harmonized_label": int(y[i]), "label_confidence": "source_label",
            "collection_timestamp": None, "timestamp_source": "UNKNOWN", "campaign_id": None,
            "campaign_id_source": "UNKNOWN", "generator_id": "trad_chehab_original", "template_id": "trad_v13",
            "transformation_id": "identity", "qr_version": qr_version_from_size(m.shape[0]),
            "qr_ecc": (r.meta or {}).get("ec_level"), "real_or_synthetic": "synthetic_render_of_real_url",
            "modality_availability": json.dumps({"image": 1, "payload": int(r.success), "context": 0, "ocr": 0}),
        })
    df = _finalize(pd.DataFrame(rows))
    return df, dark


def _detect(df: pd.DataFrame, names: list[str]) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def load_url_lists(paths, ds_id: str, limit: int | None = None) -> pd.DataFrame:
    """v1.5: corpora published as one JSON list of URL strings per class (D14 Ebbu2017). The class comes from the file
    name via the registry's label_from_filename; each file keeps its own sample ids. Then the same harmonisation as
    load_url_table (one code path for every corpus)."""
    import json as _json
    import tempfile
    ds = get(ds_id)
    frames = []
    for p in sorted(Path(x) for x in paths):
        lab = next((v for k, v in ds.get("label_from_filename", {}).items() if k in p.stem.lower()), None)
        if lab is None:
            continue
        urls = [u for u in _json.loads(p.read_text(encoding="utf-8", errors="replace")) if isinstance(u, str)]
        frames.append((p, pd.DataFrame({"url": urls, "label": lab})))
    out = []
    with tempfile.TemporaryDirectory() as td:
        for p, f in frames:
            tmp = Path(td) / f"{p.stem}.csv"
            f.to_csv(tmp, index=False)
            d = load_url_table(tmp, ds_id, limit=limit and max(1, limit // max(1, len(frames))))
            d["source_file_sha256"] = file_hash(p)
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


URL_COLS = ["url", "urls", "domain_url"]
LABEL_COLS = ["label", "class", "is_phishing", "type", "status", "final_verdict", "final_label", "verdict"]
ANNOTATION_HINTS = ("annotator", "adjudicat", "agreement", "kappa", "interrater", "inter_rater")


def describe_url_tables(base, pattern="*.csv", max_files=80) -> list[dict]:
    """v1.7: every table under `base` with its URL / label columns (header only) and row count."""
    out = []
    for p in sorted(Path(base).rglob(pattern))[:max_files]:
        try:
            head = pd.read_parquet(p).head(0) if p.suffix == ".parquet" else pd.read_csv(p, nrows=0, encoding_errors="replace")
            rows = (len(pd.read_parquet(p, columns=[head.columns[0]])) if p.suffix == ".parquet" else
                    max(sum(1 for _ in open(p, "rb")) - 1, 0))
        except Exception:
            continue
        out.append({"path": p, "file": p.name, "rows": int(rows), "url_col": _detect(head, URL_COLS),
                    "label_col": _detect(head, LABEL_COLS), "annotation_table": any(h in p.name.lower() for h in ANNOTATION_HINTS)})
    return out


def pick_url_tables(base, pattern="*.csv", k=2):
    """v1.7: the k largest tables that carry a URL and a label column. Annotation tables (per-annotator verdicts, an
    adjudicated agreement sample) are used only when no data table is usable — in v1.6 the alphabetically first two CSVs of
    PhishVN (D05) were its annotation files, so the corpus itself was never read."""
    cands = [r for r in describe_url_tables(base, pattern) if r["url_col"] and r["label_col"]]
    main = [r for r in cands if not r["annotation_table"]]
    if not main:
        main = sorted(cands, key=lambda r: ("adjudicat" not in r["file"].lower(), -r["rows"]))[:1]
    main = sorted(main, key=lambda r: -r["rows"])[:k]
    return [r["path"] for r in main], cands


def _parse_dates(col: pd.Series) -> pd.Series:
    """v1.9 — text dates 'dd/mm/yyyy' or 'mm/dd/yyyy' are read in the order the values show (a first field above 12 is a
    day), also when the column mixes them with ISO dates, as PhishVN does (dd/mm/yyyy from some sources, yyyy-mm-dd from
    others). A column without such dates is parsed by pandas exactly as before."""
    if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_numeric_dtype(col):
        return pd.to_datetime(col, errors="coerce", utc=True)
    m = col.astype(str).str.extract(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*$")
    slash = m[0].notna() & col.notna()
    if not slash.any():
        return pd.to_datetime(col, errors="coerce", utc=True)
    a, b = pd.to_numeric(m[0][slash], errors="coerce"), pd.to_numeric(m[1][slash], errors="coerce")
    day, mon = ((m[0], m[1]) if (a > 12).any() and not (b > 12).any() else
                (m[1], m[0]) if (b > 12).any() and not (a > 12).any() else (None, None))
    if day is not None:
        p_slash = pd.to_datetime((m[2] + "-" + mon.str.zfill(2) + "-" + day.str.zfill(2)).where(slash), format="%Y-%m-%d",
                                 errors="coerce", utc=True)
    else:
        p_slash = pd.to_datetime(col.where(slash), errors="coerce", utc=True)
    p_rest = pd.to_datetime(col.where(~slash), errors="coerce", utc=True) if (~slash & col.notna()).any() else p_slash.where(~slash)
    return p_slash.where(slash, p_rest)


def load_url_table(path: Path, ds_id: str, limit: int | None = None) -> pd.DataFrame:
    """Generic loader for URL tables (D02 PhreshPhish, D05 PhishVN, D06 PhiUSIIL, D01 URL subset)."""
    ds = get(ds_id)
    p = Path(path)
    raw = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False, encoding_errors="replace")
    if limit and len(raw) > limit:
        raw = raw.sample(limit, random_state=0)
    uc = _detect(raw, URL_COLS)
    lc = _detect(raw, LABEL_COLS)
    tc = _detect(raw, ["date", "timestamp", "first_seen", "collected_at", "submission_time"])
    cc = _detect(raw, ["confidence_tier", "tier", "confidence"])
    gc = _detect(raw, ["lang", "language"])
    ic = _detect(raw, ["sha256", "id", "sample_id"])
    bc = _detect(raw, ["target", "brand", "targeted_brand"])
    if uc is None or lc is None:
        raise ValueError(f"{p.name}: cannot find url/label columns in {list(raw.columns)[:20]}")
    lm = ds["label_map"]

    def harm(v):
        k = v.lower() if isinstance(v, str) else v
        if k in lm:
            return lm[k]
        try:
            return lm.get(int(k), 4)
        except Exception:
            return 4
    out = pd.DataFrame({
        "sample_id": [f"{ds_id}-{p.stem}-{i}" for i in range(len(raw))], "source_dataset": ds_id,
        "source_record_id": raw[ic].astype(str).values if ic else raw.index.astype(str), "source_file_sha256": file_hash(p),
        "payload": raw[uc].astype(str).values, "original_label": raw[lc].astype(str).values,
        "harmonized_label": raw[lc].map(harm).values,
        "label_confidence": raw[cc].astype(str).values if cc else "source_label",
        "collection_timestamp": _parse_dates(raw[tc]).astype(str).values if tc else None,
        "timestamp_source": f"column:{tc}" if tc else "UNKNOWN", "campaign_id_source": "UNKNOWN",
        "language": raw[gc].astype(str).values if gc else None, "real_or_synthetic": "real",
        "generator_id": None, "transformation_id": "identity",
        "template_id": ("brand:" + raw[bc].fillna("").astype(str)).where(raw[bc].notna(), None).values if bc else None,
    })
    out["payload_type"] = out["payload"].map(payload_type)
    unk = out.harmonized_label == 4
    if unk.any():
        top = out.original_label[unk].value_counts().head(5).to_dict()
        print(f"[{ds_id}] {p.name}: {int(unk.sum()):,} of {len(out):,} rows have a label outside the registry map "
              f"(excluded as UNKNOWN): {top}")
    out["modality_availability"] = json.dumps({"image": 0, "payload": 1, "context": 0, "ocr": 0})
    if "split" in {c.lower() for c in raw.columns}:
        out["assigned_split"] = raw[_detect(raw, ["split"])].astype(str).values
    elif ds_id == "D02":
        out["assigned_split"] = "orig_" + p.stem.split("_")[0]
    return _finalize(out)


_PANDAS_REPR = None


def unwrap_pandas_repr(text):
    """v1.9 — the codes of D16 hold `str(series)` ('100000    https://x.org/\\nName: url, dtype: object') instead of the URL.
    Returns (url, truncated) or (None, False) when the text is not such a representation. pandas shortens long values with
    '...', so those URLs are incomplete."""
    import re
    global _PANDAS_REPR
    _PANDAS_REPR = _PANDAS_REPR or re.compile(r"^\s*\d+\s+(.+?)\s*\nName: \w+, dtype: \w+\s*$", re.S)
    m = _PANDAS_REPR.match(text or "")
    if not m:
        return None, False
    u = m.group(1).strip()
    return u, u.endswith("...")


def estimate_qr_version(gray, decoded_version=None):
    """v1.9 — QR version of a clean digital render. A version reported by the decoder wins; otherwise it is measured from the
    module size (the top edge of the top-left finder pattern is 7 modules) and the symbol width. None when the image does not
    look like a clean render."""
    import cv2
    try:
        v = int(decoded_version)
        if 1 <= v <= 40:
            return v
    except (TypeError, ValueError):
        pass
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(th)
    if not len(xs):
        return None
    y0, x0, x1 = ys.min(), xs.min(), xs.max()
    row = th[y0, x0: x1 + 1] > 0
    run = int(np.argmin(row)) if not row.all() else len(row)
    if run <= 0:
        return None
    n = (x1 - x0 + 1) / (run / 7.0)
    v = int(round((n - 17) / 4))
    return v if 1 <= v <= 40 and abs(17 + 4 * v - n) < 1.0 else None


def load_qr_image_folder(root: Path, ds_id: str, decoders: list | None = None, limit: int | None = None):
    """v1.9 — public QR-image datasets published as image folders (D15, D16; registry `label_from_folder`).
    The class comes from the NEAREST folder named after it ('benign_qr_images_500', 'malicious'), never from the whole path:
    D15's top folder, '1000 QR Images of Malicious and Benign QR codes 2025', holds both words (the v1.8 loader gave every
    image the first class found anywhere in the path). The QR version is measured on the image; a 'version_N' folder is kept
    as the nominal version (template_id), which can differ: D16's 'version_2' codes are version 4-5, since their text does not
    fit in version 2. Payloads come from OFFLINE decoding only (the C3 decoders) and are never opened or resolved.
    Returns (samples, model inputs (N,1,64,64) uint8, per-image facts)."""
    import cv2
    from .decoders import ZXingAdapter, decode_strategy
    from .qrrender import to_model_input
    ds = get(ds_id)
    base = Path(root) / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"]
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
                   and p.relative_to(base).parts[0] != "extracted")
    if limit and len(files) > limit:
        rng = np.random.default_rng(0)
        files = [files[i] for i in sorted(rng.choice(len(files), size=limit, replace=False))]
    lab_map = {k.lower(): int(v) for k, v in ds.get("label_from_folder", {}).items()}
    decs = list(decoders or []) or [ZXingAdapter()]
    rows, xs, extra = [], [], []
    for p in files:
        parts = [q.lower() for q in p.relative_to(base).parts]
        lab = next((v for part in reversed(parts[:-1]) for k, v in lab_map.items() if part == k or part.startswith(k + "_")), None)
        if lab is None:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        d = decode_strategy(img, decs, "sequential")
        text = d["payload"]
        ok = [r for r in d["results"] if r.get("success")]
        meta = next((r.get("meta") or {} for r in ok if r.get("decoder_id") == "zxing_cpp"), (ok[0].get("meta") or {}) if ok else {})
        payload, note = text, ("decoded" if text is not None else "not_decoded")
        if text is not None and ds.get("payload_unwrap") == "pandas_series_repr":
            u, cut = unwrap_pandas_repr(text)
            if u is not None:
                payload, note = u, ("pandas_repr_truncated" if cut else "pandas_repr_unwrapped")
        nominal = next((int(q.split("_")[1]) for q in parts if q.startswith("version_") and q.split("_")[1].isdigit()), None)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rel = p.relative_to(base).as_posix()
        h = file_hash(p)
        ecc = str(meta.get("ec_level") or "").strip().upper()[:1] or None
        rows.append({
            "sample_id": f"{ds_id}-{len(rows):05d}", "source_dataset": ds_id, "source_record_id": rel, "source_file_sha256": h,
            "payload": payload, "payload_type": payload_type(payload) if payload else "EMPTY",
            "image_ref": rel, "image_sha256": h, "original_label": parts[-2], "harmonized_label": lab,
            "label_confidence": "source_label (class folder)", "collection_timestamp": None, "timestamp_source": "UNKNOWN",
            "campaign_id": None, "campaign_id_source": "UNKNOWN", "generator_id": f"{ds_id.lower()}_publisher_render",
            "template_id": f"nominal_version_{nominal}" if nominal else None, "transformation_id": note,
            "qr_version": estimate_qr_version(gray, meta.get("version")), "qr_ecc": ecc,
            "real_or_synthetic": ds["real_or_synthetic"],
            "modality_availability": json.dumps({"image": 1, "payload": int(payload is not None), "context": 0, "ocr": 0}),
        })
        xs.append(np.round(to_model_input(img, 64) * 255).astype(np.uint8)[None])
        extra.append({"image_side_px": int(max(gray.shape)), "file_bytes": int(p.stat().st_size), "payload_note": note,
                      "nominal_version": nominal, "decoder_agreement": float(d["features"].get("agreement") or 0.0)})
    df = _finalize(pd.DataFrame(rows)) if rows else _finalize(pd.DataFrame(columns=SAMPLE_COLUMNS))
    X = np.stack(xs) if xs else np.zeros((0, 1, 64, 64), np.uint8)
    return df, X, pd.DataFrame(extra, columns=["image_side_px", "file_bytes", "payload_note", "nominal_version", "decoder_agreement"])


def quarantine(df: pd.DataFrame, root: Path, name: str) -> pd.DataFrame:
    """Move invalid/unsupported rows to 12_QUARANTINE with a reason; returns clean frame."""
    reasons = pd.Series("", index=df.index)
    reasons[df["harmonized_label"].isna() | (df["harmonized_label"] == 4)] += "unknown_label;"
    reasons[df["transformation_id"].eq("CORRUPT")] += "corrupt_image;"
    reasons[df["payload"].isna() & df["image_ref"].isna()] += "no_evidence;"
    q = df[reasons != ""].assign(quarantine_reason=reasons[reasons != ""])
    if len(q):
        q.to_parquet(Path(root) / "01_DATA_LAKE" / "12_QUARANTINE" / f"{name}_quarantine.parquet", index=False)
    ProvenanceStore(root).log("quarantine", dataset=name, n=len(q))
    return df[reasons == ""].copy()


def save_layer(df: pd.DataFrame, root: Path, layer: str, name: str) -> Path:
    d = {"bronze": "02_BRONZE", "silver": "03_SILVER", "gold": "04_GOLD"}[layer]
    out = Path(root) / "01_DATA_LAKE" / d / f"{name}.parquet"
    df.to_parquet(out, index=False)
    if layer == "gold":
        write_lineage(df, root, f"lineage_{name}.parquet")
    return out
