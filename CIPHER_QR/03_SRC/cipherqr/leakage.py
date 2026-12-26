"""C8 — Leakage-audited partitioning.

Groups are connected components over {payload, canonical URL, registrable domain, image hash,
campaign id}: any two samples sharing one key land in the same partition. Counterfactual variants
inherit their parent's partition. Assertions fail loudly on prohibited overlap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ["train", "validation", "calibration", "test_internal"]
DEFAULT_ALLOC = {"train": 0.65, "validation": 0.15, "calibration": 0.10, "test_internal": 0.10}
GROUP_KEYS = ["payload_sha256", "canonical_url_sha256", "domain_key", "image_sha256", "campaign_id"]
SHARED_HOSTING = {"000webhostapp.com", "blogspot.com", "weebly.com", "wixsite.com", "github.io", "google.com",
                  "sites.google.com", "firebaseapp.com", "web.app", "herokuapp.com", "netlify.app", "vercel.app",
                  "wordpress.com", "godaddysites.com", "html-5.me", "azurewebsites.net", "appspot.com",
                  "ngrok.io", "glitch.me", "pages.dev", "r2.dev", "duckdns.org", "no-ip.org", "servebbs.org"}


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def add_domain_key(df: pd.DataFrame) -> pd.DataFrame:
    """Registrable domain, except on shared-hosting platforms where the full hostname is the unit."""
    from .urlutils import hostname
    df["domain_key"] = [hostname(p) if d in SHARED_HOSTING and isinstance(p, str) else d
                        for d, p in zip(df["registrable_domain"], df["payload"])]
    return df


def leakage_groups(df: pd.DataFrame, keys=GROUP_KEYS) -> np.ndarray:
    if "domain_key" not in df.columns:
        add_domain_key(df)
    n = len(df)
    dsu = DSU(n)
    for k in keys:
        if k not in df.columns:
            continue
        col = df[k]
        first = {}
        for i, v in enumerate(col.values):
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
                continue
            if v in first:
                dsu.union(first[v], i)
            else:
                first[v] = i
    return np.array([dsu.find(i) for i in range(n)])


def grouped_split(df: pd.DataFrame, alloc=DEFAULT_ALLOC, seed: int = 42, label_col="harmonized_label") -> pd.Series:
    """Greedy label-stratified allocation of whole groups to splits (targets are soft under group constraints)."""
    g = leakage_groups(df)
    tmp = pd.DataFrame({"g": g, "y": df[label_col].values})
    stats = tmp.groupby("g")["y"].agg(["size", "mean"]).reset_index()
    rng = np.random.default_rng(seed)
    stats = stats.iloc[rng.permutation(len(stats))]
    stats = stats.sort_values("size", ascending=False, kind="stable")
    total = len(df)
    tgt = {s: alloc[s] * total for s in alloc}
    pos_rate = tmp["y"].mean()
    cur_n = {s: 0 for s in alloc}
    cur_pos = {s: 0.0 for s in alloc}
    assign = {}
    for row in stats.itertuples():
        def score(s):
            deficit = (tgt[s] - cur_n[s]) / max(tgt[s], 1)
            new_rate = (cur_pos[s] + row.mean * row.size) / (cur_n[s] + row.size)
            return deficit - 0.5 * abs(new_rate - pos_rate)
        s = max(alloc, key=score)
        assign[row.g] = s
        cur_n[s] += row.size
        cur_pos[s] += row.mean * row.size
    return pd.Series([assign[x] for x in g], index=df.index, name="assigned_split"), g


def overlap_matrix(df: pd.DataFrame, split_col="assigned_split", keys=("payload_sha256", "canonical_url_sha256",
                   "domain_key", "image_sha256")) -> pd.DataFrame:
    if "domain_key" in keys and "domain_key" not in df.columns and "registrable_domain" in df.columns:
        add_domain_key(df)
    rows = []
    splits = sorted(df[split_col].dropna().unique())
    for k in keys:
        if k not in df.columns:
            continue
        sets = {s: set(v for v in df.loc[df[split_col] == s, k].dropna() if v != "") for s in splits}
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                rows.append({"key": k, "split_a": a, "split_b": b, "n_overlap": len(sets[a] & sets[b])})
    return pd.DataFrame(rows, columns=["key", "split_a", "split_b", "n_overlap"])


def cross_corpus_overlap(frames: dict[str, pd.DataFrame], key="canonical_url_sha256") -> pd.DataFrame:
    names = list(frames)
    m = pd.DataFrame(0, index=names, columns=names)
    sets = {n: set(frames[n][key].dropna()) for n in names}
    for a in names:
        for b in names:
            m.loc[a, b] = len(sets[a] & sets[b])
    return m


def assert_no_leakage(df: pd.DataFrame, split_col="assigned_split", allowed: set | None = None):
    om = overlap_matrix(df, split_col)
    bad = om[om.n_overlap > 0]
    if allowed:
        bad = bad[~bad.apply(lambda r: (r.split_a, r.split_b) in allowed, axis=1)]
    if len(bad):
        raise AssertionError(f"PROHIBITED OVERLAP DETECTED:\n{bad}")
    return om


def exact_and_near_duplicates(df: pd.DataFrame, images: np.ndarray | None = None, phash_thresh: int = 4) -> pd.DataFrame:
    out = []
    for k in ["payload_sha256", "canonical_url_sha256", "image_sha256"]:
        dup = df[df[k].notna() & df.duplicated(k, keep=False)]
        for v, grp in dup.groupby(k):
            labs = grp["harmonized_label"].unique()
            out.append({"type": f"exact_{k}", "key": v, "n": len(grp), "label_conflict": len(labs) > 1,
                        "sample_ids": ",".join(grp.sample_id.head(20))})
    if images is not None and len(images):
        import imagehash
        from PIL import Image
        hs = [imagehash.phash(Image.fromarray((m.astype(np.uint8) * 255))) for m in images]
        hv = np.array([int(str(h), 16) for h in hs], dtype=np.uint64)
        buckets = {}
        for i, h in enumerate(hv):
            buckets.setdefault(int(h) >> 48, []).append(i)
        for idx in buckets.values():
            for a in range(len(idx)):
                for b in range(a + 1, min(len(idx), a + 50)):
                    d = bin(int(hv[idx[a]]) ^ int(hv[idx[b]])).count("1")
                    if d <= phash_thresh:
                        out.append({"type": "near_phash", "key": f"{idx[a]}-{idx[b]}", "n": 2, "hamming": d,
                                    "label_conflict": df.iloc[idx[a]].harmonized_label != df.iloc[idx[b]].harmonized_label,
                                    "sample_ids": f"{df.iloc[idx[a]].sample_id},{df.iloc[idx[b]].sample_id}"})
    return pd.DataFrame(out)


def resolve_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one row per payload; drop label-conflicting payloads entirely (ambiguous ground truth)."""
    key = df["payload_sha256"].fillna(df["image_sha256"])
    conflict = df.groupby(key)["harmonized_label"].transform("nunique") > 1
    removed_conf = df[conflict].assign(removal_reason="label_conflict")
    d2 = df[~conflict]
    k2 = key[~conflict]
    dup = d2[k2.duplicated(keep="first").values]
    removed = pd.concat([removed_conf, dup.assign(removal_reason="exact_duplicate")])
    return d2[~k2.duplicated(keep="first").values].copy(), removed


def freeze_splits(df: pd.DataFrame, root: Path, name: str, split_col="assigned_split") -> dict:
    out = {}
    base = Path(root) / "01_DATA_LAKE" / "08_SPLITS"
    for s, grp in df.groupby(split_col):
        ids = "\n".join(sorted(grp.sample_id.astype(str)))
        out[s] = {"n": len(grp), "pos_rate": float((grp.harmonized_label == 1).mean()),
                  "sha256": hashlib.sha256(ids.encode()).hexdigest()}
        d = base / (s if s in SPLITS or (base / s).exists() else "")
        d.mkdir(parents=True, exist_ok=True)
        grp[["sample_id", "harmonized_label", "source_dataset"]].to_parquet(d / f"{name}_{s}.parquet", index=False)
    p = base.parent / "09_MANIFESTS" / f"frozen_split_hashes_{name}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    df[["sample_id", split_col, "source_dataset", "harmonized_label"]].to_parquet(
        base.parent / "09_MANIFESTS" / f"split_manifest_{name}.parquet", index=False)
    return out


def verify_frozen(df: pd.DataFrame, root: Path, name: str, split_col="assigned_split") -> bool:
    p = Path(root) / "01_DATA_LAKE" / "09_MANIFESTS" / f"frozen_split_hashes_{name}.json"
    ref = json.loads(p.read_text(encoding="utf-8"))
    for s, grp in df.groupby(split_col):
        ids = "\n".join(sorted(grp.sample_id.astype(str)))
        if ref[s]["sha256"] != hashlib.sha256(ids.encode()).hexdigest():
            raise AssertionError(f"split {s} changed after freezing")
    return True
