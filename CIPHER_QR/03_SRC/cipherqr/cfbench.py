"""C1 — CF-QRBench: Counterfactual QR Twin Benchmark, X = G(U, Z).

* semantic-preserving twins: same payload U, different rendering factors Z;
* semantic-changing twins: different, independently labelled payload U', same Z;
* every twin is verified by independent offline decoding; "semantic preservation"
  (same U by construction) is recorded separately from "successful extraction";
* generation is deterministic and on-demand (seeded by payload hash + factor id),
  so millions of images never need to be stored;
* releasable manifests carry payload hashes only (no active destinations).
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from .qrrender import RenderConfig, make_qr, qr_version_from_size

FACTORS = {
    "generator": ["segno", "qrcode"],
    "error": ["L", "M", "Q", "H"],
    "mask": [None, 0, 3, 6],
    "module_px": [3, 5, 8],
    "border": [1, 4],
    "fg": [(0, 0, 0), (20, 40, 120), (120, 20, 60)],
    "bg": [(255, 255, 255), (235, 225, 200)],
    "jpeg_quality": [None, 60, 30],
    "blur_sigma": [0.0, 0.8],
}
HELDOUT = {"generator": ["qrcode"], "error": ["H"], "fg": [(120, 20, 60)]}


def _seed(payload: str, salt: str) -> int:
    return int(hashlib.sha256((payload + "|" + salt).encode()).hexdigest()[:8], 16)


def sample_configs(payload: str, n: int, heldout: bool = False, salt: str = "cf") -> list[RenderConfig]:
    """Deterministic fractional-factorial draw of n rendering configurations for one payload."""
    rng = np.random.default_rng(_seed(payload, salt))
    out = []
    for k in range(n):
        f = {}
        for name, levels in FACTORS.items():
            pool = HELDOUT[name] if heldout and name in HELDOUT else [v for v in levels if not (name in HELDOUT and v in HELDOUT[name])] or levels
            f[name] = pool[rng.integers(len(pool))]
        if f["generator"] == "qrcode" and f["mask"] is not None:
            f["mask"] = int(f["mask"])
        out.append(RenderConfig(**f))
    return out


def latin_square_design(n_payloads: int, factors=("generator", "error", "module_px")) -> pd.DataFrame:
    """Balanced (orthogonal) factor assignment across payload groups for efficient factorial analysis."""
    levels = [FACTORS[f] for f in factors]
    combos = list(itertools.product(*levels))
    return pd.DataFrame([dict(zip(factors, combos[i % len(combos)])) for i in range(n_payloads)])


def build_twins(samples: pd.DataFrame, decoders: list, n_variants: int = 3, heldout: bool = False,
                include_semantic_changing: bool = True, seed: int = 42, return_images: bool = True, transform=None):
    """Returns (manifest DataFrame, list of images). Variants inherit the parent's split and label."""
    from .decoders import reliability_features, run_all
    rows, imgs = [], []
    src = samples[samples.payload_type.isin(["URL", "TEXT", "WIFI"]) & samples.payload.notna()]
    for r in src.itertuples():
        for k, cfg in enumerate(sample_configs(r.payload, n_variants, heldout=heldout)):
            try:
                mat, img = make_qr(r.payload, cfg)
            except Exception as e:
                rows.append({"cf_id": f"{r.sample_id}-cf{k}", "parent_sample_id": r.sample_id, "status": f"ENCODE_FAIL:{type(e).__name__}"})
                if return_images:
                    imgs.append(None)
                continue
            res = run_all(img, decoders)
            f = reliability_features(res)
            rows.append({
                "cf_id": f"{r.sample_id}-cf{k}{'H' if heldout else ''}", "parent_sample_id": r.sample_id,
                "pair_type": "semantic_preserving", "payload_sha256": r.payload_sha256,
                "harmonized_label": r.harmonized_label, "assigned_split": r.assigned_split,
                "config_id": cfg.id(), **{f"z_{a}": str(b) for a, b in cfg.to_dict().items()},
                "qr_version": qr_version_from_size(mat.shape[0]), "payload_len": len(r.payload),
                "semantic_preserved_by_construction": True,
                "extraction_success": f["n_success"] > 0,
                "extraction_exact": f["consensus_payload"] == r.payload, "decoder_agreement": f["agreement"],
                "heldout_style": heldout, "status": "OK",
            })
            if return_images:
                imgs.append(transform(img) if transform is not None else img)
    man = pd.DataFrame(rows)
    if include_semantic_changing and len(man):
        man = pd.concat([man, semantic_changing_pairs(man, seed)], ignore_index=True)
    return man, imgs


def semantic_changing_pairs(man: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Pair each variant with a variant of an independently labelled payload rendered with the SAME config
    when available (matched Z, changed U). Pairs never cross splits."""
    ok = man[man.status.eq("OK")]
    rng = np.random.default_rng(seed)
    rows = []
    for (split, cid), grp in ok.groupby(["assigned_split", "config_id"]):
        if grp.parent_sample_id.nunique() < 2:
            continue
        g = grp.sample(frac=1, random_state=int(rng.integers(1 << 30)))
        for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()):
            if a.parent_sample_id != b.parent_sample_id:
                rows.append({"cf_id": f"{a.cf_id}~{b.cf_id}", "parent_sample_id": a.parent_sample_id,
                             "pair_type": "semantic_changing", "partner_cf_id": b.cf_id, "config_id": cid,
                             "assigned_split": split, "label_changed": a.harmonized_label != b.harmonized_label,
                             "status": "PAIR"})
    return pd.DataFrame(rows)


def releasable_manifest(man: pd.DataFrame) -> pd.DataFrame:
    """Drop anything that could expose an active destination."""
    drop = [c for c in man.columns if c in ("payload", "canonical_url")]
    return man.drop(columns=drop)


def benchmark_stats(man: pd.DataFrame) -> pd.DataFrame:
    ok = man[man.pair_type.eq("semantic_preserving")] if "pair_type" in man else man
    g = ok.groupby(["z_generator", "z_error"], dropna=False)
    return g.agg(n=("cf_id", "size"), decode_success=("extraction_success", "mean"),
                 exact_payload=("extraction_exact", "mean"), agreement=("decoder_agreement", "mean"),
                 mean_version=("qr_version", "mean")).reset_index()
