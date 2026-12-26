"""Data-lake governance (v1.4): executable data contracts, Croissant metadata, W3C PROV lineage, datasheets and the
N18 cross-source label-consistency audit.

* Data contracts — every layer (bronze / silver / gold / splits / external) is checked against declarative expectations
  (schema, domains, uniqueness, null rates, hash formats, label balance, payload capacity, split disjointness, temporal
  parse rate). Each check returns PASS / WARN / FAIL with the observed value; FAIL on a *critical* check stops the
  pipeline (the experiment registry records the failure). Results: 01_DATA_LAKE/14_CONTRACTS/.
* Croissant (MLCommons) JSON-LD — one metadata file per dataset: distribution (files + SHA-256 from the provenance
  manifest), record set with fields, licence, citation, and the harmonised label mapping. 01_DATA_LAKE/15_METADATA_CROISSANT/.
* W3C PROV-JSON — entities (raw files, layers, splits, models' result files), activities (acquire, harmonise, split, render,
  train), agents (cipherqr version, profile). 01_DATA_LAKE/16_LINEAGE_PROV/prov.json.
* Datasheets (Gebru et al. 2021) — one Markdown datasheet per dataset, answered from the registry + measured statistics.
* N18 — the same canonical URL (SHA-256) appearing in two corpora with different labels: conflict rate per corpus pair;
  conflicting URLs are quarantined by hash (never by plain URL) and excluded from external tests.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import DATASETS

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _chk(name, layer, ok, observed, expected, critical=False, warn_only=False):
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    return {"layer": layer, "check": name, "status": status, "critical": bool(critical and not ok and not warn_only),
            "observed": observed if isinstance(observed, (int, float, str, bool)) or observed is None else str(observed),
            "expected": expected}


def check_frame(df: pd.DataFrame, layer: str, required=None, label_domain=(0, 1, 2, 3, 4), split_col=None,
                min_rows=1, max_payload_len=2953, min_minority_share=0.05) -> list[dict]:
    """Declarative expectations for one table of the lake."""
    out = []
    required = required or ["sample_id", "source_dataset", "payload", "harmonized_label"]
    miss = [c for c in required if c not in df.columns]
    out.append(_chk("required_columns", layer, not miss, ",".join(miss) or "none missing", "all present", critical=True))
    out.append(_chk("min_rows", layer, len(df) >= min_rows, len(df), f">= {min_rows}", critical=True))
    if miss or not len(df):
        return out
    out.append(_chk("sample_id_unique", layer, df.sample_id.is_unique, int(df.sample_id.duplicated().sum()), "0 duplicates", critical=True))
    lab = pd.to_numeric(df.harmonized_label, errors="coerce")
    bad = int((~lab.isin(label_domain)).sum())
    out.append(_chk("label_domain", layer, bad == 0, bad, f"labels in {label_domain}", critical=True))
    binl = lab[lab.isin([0, 1])]
    share = float(min(binl.mean(), 1 - binl.mean())) if len(binl) else 0.0
    out.append(_chk("class_balance", layer, share >= min_minority_share, round(share, 4), f"minority share >= {min_minority_share}",
                    warn_only=True))
    urls = df.payload.dropna().astype(str)
    out.append(_chk("payload_null_rate", layer, df.payload.isna().mean() <= 0.05, round(float(df.payload.isna().mean()), 4), "<= 0.05",
                    warn_only=True))
    too_long = int((urls.str.len() > max_payload_len).sum())
    out.append(_chk("payload_fits_qr_capacity", layer, too_long == 0, too_long, f"len <= {max_payload_len} (QR v40-L bytes)",
                    warn_only=True))
    ctrl = int(urls.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", regex=True).sum())
    out.append(_chk("no_control_characters", layer, ctrl == 0, ctrl, "0 payloads with control chars", warn_only=True))
    for col in ("payload_sha256", "canonical_url_sha256"):
        if col in df.columns:
            v = df[col].dropna().astype(str)
            badh = int((~v.str.match(HEX64)).sum())
            out.append(_chk(f"{col}_format", layer, badh == 0, badh, "lowercase hex SHA-256", critical=True))
    if "collection_timestamp" in df.columns and df.collection_timestamp.notna().any():
        t = pd.to_datetime(df.collection_timestamp, errors="coerce", utc=True)
        nn = df.collection_timestamp.isna() | df.collection_timestamp.astype(str).isin(["None", "NaT", "nan", "<NA>", ""])
        rate = float(t.notna().sum() / max((~nn).sum(), 1))
        out.append(_chk("timestamp_parse_rate", layer, rate >= 0.95, round(rate, 4), ">= 0.95 of non-empty", warn_only=True))
        fut = int((t > pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).sum())
        out.append(_chk("no_future_timestamps", layer, fut == 0, fut, "0", warn_only=True))
    if split_col and split_col in df.columns:
        from .leakage import SPLITS
        unk = sorted(set(df[split_col].dropna()) - set(SPLITS))
        out.append(_chk("split_values", layer, not unk, ",".join(map(str, unk)) or "ok", f"subset of {SPLITS}", critical=True))
        for key in ("payload_sha256", "canonical_url_sha256", "domain_key"):
            if key in df.columns:
                k = df[[key, split_col]].dropna()
                multi = int((k.groupby(key)[split_col].nunique() > 1).sum())
                out.append(_chk(f"split_disjoint_{key}", layer, multi == 0, multi, "0 keys in two splits", critical=True))
    return out


def run_contracts(frames: dict, root: Path, stop_on_critical=True) -> pd.DataFrame:
    """frames: {layer_name: (DataFrame, kwargs for check_frame)}. Writes 14_CONTRACTS/contract_report.{csv,json}."""
    rows = []
    for layer, (df, kw) in frames.items():
        rows += check_frame(df, layer, **(kw or {}))
    rep = pd.DataFrame(rows)
    out = Path(root) / "01_DATA_LAKE" / "14_CONTRACTS"
    out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out / "contract_report.csv", index=False)
    summ = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_checks": len(rep),
            "by_status": rep.status.value_counts().to_dict() if len(rep) else {},
            "critical_failures": rep[rep.critical].to_dict("records") if len(rep) else []}
    (out / "contract_report.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    if stop_on_critical and summ["critical_failures"]:
        raise RuntimeError(f"data contract violated: {summ['critical_failures'][:3]}")
    return rep


def cross_source_consistency(frames: dict, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """frames: {corpus_name: DataFrame with canonical_url_sha256, harmonized_label}. For each corpus pair: shared canonical
    URLs, label agreement, conflicts. Conflicting hashes go to 12_QUARANTINE/n18_label_conflicts.csv (hashes only)."""
    keep = {}
    for name, df in frames.items():
        d = df[df.harmonized_label.isin([0, 1])][["canonical_url_sha256", "harmonized_label"]].dropna()
        g = d.groupby("canonical_url_sha256").harmonized_label
        keep[name] = g.first().astype(int).where(g.nunique() == 1, -1)
    names = list(keep)
    rows, conf = [], []
    for i, a in enumerate(names):
        self_c = int((keep[a] == -1).sum())
        rows.append({"corpus_a": a, "corpus_b": a, "n_a": int(len(keep[a])), "n_b": int(len(keep[a])), "shared_urls": int(len(keep[a])),
                     "label_conflicts": self_c, "conflict_rate": self_c / max(len(keep[a]), 1), "jaccard": 1.0})
        for b in names[i + 1:]:
            s = keep[a].to_frame("la").join(keep[b].to_frame("lb"), how="inner")
            c = s[(s.la != s.lb) | (s.la == -1) | (s.lb == -1)]
            union = len(keep[a]) + len(keep[b]) - len(s)
            rows.append({"corpus_a": a, "corpus_b": b, "n_a": int(len(keep[a])), "n_b": int(len(keep[b])), "shared_urls": int(len(s)),
                         "label_conflicts": int(len(c)), "conflict_rate": float(len(c) / max(len(s), 1)),
                         "jaccard": float(len(s) / max(union, 1))})
            conf.append(pd.DataFrame({"canonical_url_sha256": c.index.values, "corpus_a": a, "corpus_b": b,
                                      "label_a": c.la.values.astype(int), "label_b": c.lb.values.astype(int)}))
    cols = ["canonical_url_sha256", "corpus_a", "corpus_b", "label_a", "label_b"]
    pairs = pd.DataFrame(rows)
    conflicts = pd.concat(conf, ignore_index=True)[cols] if conf else pd.DataFrame(columns=cols)
    if root is not None:
        q = Path(root) / "01_DATA_LAKE" / "12_QUARANTINE"
        q.mkdir(parents=True, exist_ok=True)
        conflicts.to_csv(q / "n18_label_conflicts.csv", index=False)
        r = Path(root) / "07_RESULTS" / "real_world"
        r.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(r / "n18_cross_source_consistency.csv", index=False)
    return pairs, conflicts


CROISSANT_CTX = {
    "@language": "en", "@vocab": "https://schema.org/", "cr": "http://mlcommons.org/croissant/", "sc": "https://schema.org/",
    "dct": "http://purl.org/dc/terms/", "rai": "http://mlcommons.org/croissant/RAI/", "conformsTo": "dct:conformsTo",
    "citeAs": "cr:citeAs", "recordSet": "cr:recordSet", "field": "cr:field", "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "source": "cr:source", "fileObject": "cr:fileObject", "extract": "cr:extract", "column": "cr:column",
}


def croissant(ds: dict, files: pd.DataFrame | None, stats: dict | None = None) -> dict:
    dist = []
    if files is not None and len(files):
        for r in files.itertuples():
            dist.append({"@type": "cr:FileObject", "@id": str(r.original_filename), "name": str(r.original_filename),
                         "contentUrl": str(r.download_url or ds.get("official_url", "")), "sha256": str(r.sha256),
                         "contentSize": f"{int(r.file_size_bytes)} B",
                         "encodingFormat": "application/x-parquet" if str(r.original_filename).endswith(".parquet") else "application/octet-stream"})
    fields = [{"@type": "cr:Field", "@id": f"samples/{n}", "name": n, "dataType": t, "description": d} for n, t, d in [
        ("payload", "sc:Text", "QR payload / URL string (never resolved)"), ("harmonized_label", "sc:Integer", "0 benign, 1 phishing"),
        ("canonical_url_sha256", "sc:Text", "SHA-256 of the canonicalised URL (leakage grouping key)"),
        ("collection_timestamp", "sc:Date", "publisher collection date when available"), ("assigned_split", "sc:Text", "frozen split")]]
    doc = {"@context": CROISSANT_CTX, "@type": "sc:Dataset", "conformsTo": "http://mlcommons.org/croissant/1.0",
           "name": ds["name"], "url": ds.get("official_url", ""), "license": ds.get("license", "UNKNOWN"),
           "citeAs": ds.get("citation", ""), "sameAs": f"https://doi.org/{ds['doi']}" if ds.get("doi") else None,
           "description": f"{ds['name']} as harmonised by CIPHER-QR (role: {ds.get('role', '')}).",
           "isAccessibleForFree": True, "distribution": dist,
           "recordSet": [{"@type": "cr:RecordSet", "@id": "samples", "name": "samples", "field": fields}],
           "rai:dataCollection": ds.get("real_or_synthetic", ""), "rai:dataUseCases": ds.get("role", ""),
           "rai:dataLimitations": "URLs are inert strings; payloads never resolved. Labels as published, harmonised by label_map.",
           "cipherqr:label_map": {str(k): v for k, v in (ds.get("label_map") or {}).items()},
           "cipherqr:measured": stats or {}}
    return {k: v for k, v in doc.items() if v is not None}


def write_croissant(root: Path, frames: dict) -> list[Path]:
    root = Path(root)
    src = root / "01_DATA_LAKE" / "00_REGISTRY" / "data_sources.csv"
    files = pd.read_csv(src) if src.exists() else pd.DataFrame()
    out = root / "01_DATA_LAKE" / "15_METADATA_CROISSANT"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ds in DATASETS:
        f = files[files.dataset_id == ds["dataset_id"]] if len(files) else None
        fr = [v for k, v in frames.items() if k.split(":")[0] == ds["dataset_id"]]
        stats = {}
        if fr:
            d = pd.concat(fr)
            lab = pd.to_numeric(d.harmonized_label, errors="coerce")
            stats = {"n_records": int(len(d)), "n_phishing": int((lab == 1).sum()), "n_benign": int((lab == 0).sum()),
                     "median_payload_len": float(d.payload.dropna().astype(str).str.len().median()) if d.payload.notna().any() else None}
        if f is None or not len(f):
            if not stats:
                continue
        p = out / f"{ds['dataset_id']}_croissant.json"
        p.write_text(json.dumps(croissant(ds, f, stats), indent=2, default=str), encoding="utf-8")
        paths.append(p)
    return paths


def write_prov(root: Path, profile: str, version: str = "1.4.0") -> Path:
    """Builds a PROV-JSON document from the provenance log, frozen split manifests and the experiment registry."""
    root = Path(root)
    lake = root / "01_DATA_LAKE"
    doc = {"prefix": {"cq": "https://github.com/cipher-qr#", "prov": "http://www.w3.org/ns/prov#"},
           "entity": {}, "activity": {}, "agent": {}, "wasGeneratedBy": {}, "used": {}, "wasDerivedFrom": {}, "wasAssociatedWith": {}}
    agent = f"cq:cipherqr_{version}_{profile}"
    doc["agent"][agent] = {"prov:type": "prov:SoftwareAgent", "cq:profile": profile}
    k = 0

    def rel(kind, a, b):
        nonlocal k
        k += 1
        doc[kind][f"_:{kind}{k}"] = {("prov:activity" if kind in ("wasGeneratedBy", "used") else "prov:generatedEntity"): a,
                                    ("prov:entity" if kind in ("wasGeneratedBy", "used") else "prov:usedEntity"): b}
    prov = lake / "10_PROVENANCE" / "provenance.jsonl"
    raw_ids = []
    if prov.exists():
        for line in prov.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event") == "file_recorded":
                eid = f"cq:raw/{r['sha256'][:16]}"
                doc["entity"][eid] = {"prov:label": r.get("original_filename"), "cq:sha256": r.get("sha256"),
                                      "cq:dataset": r.get("dataset_id"), "cq:license": r.get("license"),
                                      "prov:atLocation": r.get("download_url")}
                raw_ids.append(eid)
    steps = [("acquire", None), ("harmonize", "cq:layer/bronze_silver_gold"), ("split", "cq:layer/frozen_splits"),
             ("render", "cq:layer/qr_renders"), ("train_evaluate", "cq:results/07_RESULTS")]
    prev = raw_ids
    for name, ent in steps:
        act = f"cq:activity/{name}"
        doc["activity"][act] = {"prov:label": name}
        doc["wasAssociatedWith"][f"_:assoc_{name}"] = {"prov:activity": act, "prov:agent": agent}
        for e in prev:
            rel("used", act, e)
        if ent:
            doc["entity"][ent] = {"prov:label": ent.split("/")[-1]}
            rel("wasGeneratedBy", act, ent)
            for e in prev:
                rel("wasDerivedFrom", ent, e)
            prev = [ent]
    for p in sorted((lake / "09_MANIFESTS").glob("frozen_split_hashes_*.json")):
        eid = f"cq:split/{p.stem}"
        try:
            doc["entity"][eid] = {"prov:label": p.stem, "cq:split_hashes": json.loads(p.read_text(encoding="utf-8"))}
        except Exception:
            continue
        rel("wasDerivedFrom", eid, "cq:layer/bronze_silver_gold")
    out = lake / "16_LINEAGE_PROV" / "prov.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    return out


def write_datasheets(root: Path, frames: dict) -> list[Path]:
    out = Path(root) / "01_DATA_LAKE" / "13_DOCUMENTATION" / "datasheets"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ds in DATASETS:
        fr = [v for k, v in frames.items() if k.split(":")[0] == ds["dataset_id"]]
        if fr:
            d = pd.concat(fr)
            lab = pd.to_numeric(d.harmonized_label, errors="coerce")
            ln = d.payload.dropna().astype(str).str.len()
            t = pd.to_datetime(d.collection_timestamp, errors="coerce", utc=True) if "collection_timestamp" in d else pd.Series([], dtype="datetime64[ns, UTC]")
            measured = (f"- records: {len(d):,} (phishing {int((lab == 1).sum()):,}, benign {int((lab == 0).sum()):,}, "
                        f"other/unknown {int((~lab.isin([0, 1])).sum()):,})\n- payload length: median {ln.median():.0f}, "
                        f"p95 {ln.quantile(.95):.0f}\n- collection dates: {t.min()} → {t.max()}\n"
                        f"- distinct registrable domains: {d.registrable_domain.nunique():,}")
        else:
            measured = "- not acquired in this run"
        text = f"""# Datasheet — {ds['dataset_id']} {ds['name']}
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: {ds.get('role', '')}
- Citation: {ds.get('citation', '')}

## Composition
- Modalities: {', '.join(ds.get('modalities', []))}; real or synthetic: {ds.get('real_or_synthetic', '')}
{measured}
- Label mapping applied: `{ds.get('label_map')}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: {ds.get('official_url', '')}; acquisition method: `{ds.get('acquire', {}).get('method')}`
- Notes: {ds.get('acquire', {}).get('note', '—')}

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: {ds.get('license', 'UNKNOWN')}; DOI: {ds.get('doi') or '—'}; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
"""
        p = out / f"{ds['dataset_id']}_datasheet.md"
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths


def stage_governance(st):
    """Notebook section 08b — contracts on every lake table built so far, N18, Croissant, PROV, datasheets."""
    from .experiments import save_json
    root = Path(st.cfg.root)
    with st.reg.run("E03b_data_governance", resume=False) as r:
        frames = {}
        if getattr(st, "df", None) is not None:
            frames["gold:D03"] = (st.df, {"split_col": "assigned_split"})
        for k, v in (getattr(st, "external", {}) or {}).items():
            frames[f"external:{k}"] = (v, {"min_minority_share": 0.0})
        for k, v in (getattr(st, "public_qr", {}) or {}).items():
            frames[f"public_qr:{k}"] = (v[0], {"min_minority_share": 0.0})
        rep = run_contracts(frames, root, stop_on_critical=False)
        crit = rep[rep.critical] if len(rep) else rep
        r["checks"] = len(rep)
        r["status_counts"] = rep.status.value_counts().to_dict() if len(rep) else {}
        r["critical_failures"] = int(len(crit))
        corpora = {"D03": st.df} if getattr(st, "df", None) is not None else {}
        corpora.update({k: v for k, v in (getattr(st, "external", {}) or {}).items()})
        pairs, conflicts = cross_source_consistency(corpora, root)
        st.label_conflicts = set(conflicts.canonical_url_sha256) if len(conflicts) else set()
        removed = {}
        if st.label_conflicts:
            for k in list((getattr(st, "external", {}) or {})):
                v = st.external[k]
                m = v.canonical_url_sha256.isin(st.label_conflicts)
                if m.any():
                    st.external[k] = v[~m].reset_index(drop=True)
                    removed[k] = int(m.sum())
        r["n18_removed_from_external"] = removed
        allf = {**({"D03:gold": st.df} if getattr(st, "df", None) is not None else {}), **(getattr(st, "external", {}) or {}),
                **{f"{k}:public_qr": v[0] for k, v in (getattr(st, "public_qr", {}) or {}).items()}}
        cro = write_croissant(root, allf)
        prov = write_prov(root, st.cfg.profile.name)
        sheets = write_datasheets(root, allf)
        summ = {"contracts": r["status_counts"], "critical_failures": r["critical_failures"],
                "n18_pairs": len(pairs), "n18_conflicting_urls": int(len(conflicts)), "n18_conflict_records": int(len(conflicts)),
                "n18_distinct_conflicting_urls": int(len(st.label_conflicts)), "n18_rows_removed": int(sum(removed.values())),
                "n18_removed_from_external": removed,
                "n18_max_conflict_rate": float(pairs[pairs.corpus_a != pairs.corpus_b].conflict_rate.max())
                if (pairs.corpus_a != pairs.corpus_b).any() else None,
                "croissant_files": [p.name for p in cro], "prov": str(prov.relative_to(root)), "datasheets": len(sheets)}
        save_json(summ, root / "07_RESULTS" / "real_world" / "governance_summary.json")
        r.update({k: v for k, v in summ.items() if not isinstance(v, list)})
        print(json.dumps(summ, indent=1, default=str))
        if len(crit):
            print("CRITICAL contract failures:\n", crit[["layer", "check", "observed", "expected"]].to_string(index=False))
    return st
