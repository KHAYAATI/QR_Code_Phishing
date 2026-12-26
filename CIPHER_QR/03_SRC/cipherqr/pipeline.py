"""End-to-end CIPHER-QR pipeline. Each stage_* function is one notebook section; results are written to
07_RESULTS, every stage is tracked in the experiment registry (COMPLETED/FAILED/BLOCKED/NOT_APPLICABLE)."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import acquisition, cfbench, decoders as D, extras, features as FE, harmonize, leakage, metrics as MT
from . import registry as RG, selective as SEL, shortcut as SC, stats as ST
from .config import init_project, set_seed
from .experiments import Registry, manifest_hash, save_json
from .provenance import ProvenanceStore, file_hash
from .qrrender import RenderConfig, render, to_model_input


class LazyRenders:
    """Deterministic on-demand rendering of module matrices (avoids holding ~3 GB of BGR images in RAM)."""

    def __init__(self, dark, cfg):
        self.dark, self.cfg = dark, cfg

    def __len__(self):
        return len(self.dark)

    def __getitem__(self, i):
        return render(self.dark[int(i)], self.cfg)


class S:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(S_, sub, name):
    p = S_.cfg.root / "07_RESULTS" / sub / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _arrays(st, name, **arrs):
    """Raw arrays behind every figure (07_RESULTS/arrays/<name>.npz) so figures can be regenerated from files."""
    p = _res(st, "arrays", f"{name}.npz")
    def _fix(v):
        a = np.asarray(v)
        return a.astype("U") if a.dtype == object else a
    np.savez_compressed(p, **{k: _fix(v) for k, v in arrs.items()})
    return p


def _thr_threads():
    try:
        import torch
        torch.set_num_threads(max(1, min(8, __import__("os").cpu_count() or 1)))
    except Exception:
        pass


def hardware_config(device):
    """Adapts parallelism and batch size to the machine (e.g. Xeon 8C/16T + Quadro P6000 24 GB -> n_jobs 14, batch 256)."""
    import os
    cpus = os.cpu_count() or 2
    small = cpus <= 4
    hw = {"cpus": cpus, "n_jobs": cpus if small else max(1, cpus - 2),
          "torch_threads": cpus if small else (min(16, cpus) if device != "cuda" else max(1, min(8, cpus // 2))), "batch": 128, "vram_gb": 0.0}
    try:
        import torch
        torch.set_num_threads(hw["torch_threads"])
        if device == "cuda":
            hw["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            hw["batch"] = 256 if hw["vram_gb"] >= 12 else 128 if hw["vram_gb"] >= 6 else 64
    except Exception:
        pass
    return hw


def stage_setup(root, profile="SMOKE", allow_network=True):
    from . import novelty
    from .env import environment_report, smoke_train_test
    cfg = init_project(root, profile, allow_network_downloads=allow_network)
    _thr_threads()
    reg = Registry(cfg.root, cfg.profile.name, cfg.config_hash())
    import os as _os
    src = str(Path(__file__).resolve().parents[1])
    if src not in _os.environ.get("PYTHONPATH", ""):
        _os.environ["PYTHONPATH"] = src + _os.pathsep + _os.environ.get("PYTHONPATH", "")
    st = S(cfg=cfg, reg=reg, results={})
    st.hw = hardware_config(cfg.device)
    print("hardware config:", st.hw)
    with reg.run("E00_environment", resume=False) as r:
        env = environment_report(cfg.root)
        env["smoke_train"] = smoke_train_test(cfg.device)
        r["missing_required"] = env["missing_required"]
        st.env = env
    RG.write_registry(cfg.root)
    novelty.write_novelty_registry(cfg.root)
    st.decoders = D.available_decoders()
    st.decoder_ids = [d.id for d in st.decoders]
    print(f"profile={cfg.profile.name} device={cfg.device} decoders={st.decoder_ids}")
    return st


def stage_acquire(st, ids=None, local_sources: dict | None = None, inbox_dirs=None, search_downloads: bool = True):
    """v1.6: every source is tried over the network first (retries, then a second pass); files you already downloaded are
    found automatically (DATA_INBOX, the notebook folder, Downloads — top level only, dataset file names only) and are used
    for D01 and whenever a source stays unreachable. local_sources: {dataset_id: path or [paths]} adds files explicitly."""
    with st.reg.run("E01_acquisition", resume=False) as r:
        dirs = [Path(d) for d in (inbox_dirs or acquisition.default_inbox_dirs(st.cfg.root, search_downloads))]
        inbox = [d for d in dirs if d.name.upper() == "DATA_INBOX"]
        stray = acquisition.stray_archives([d for d in dirs if d not in inbox])
        for f in stray:
            print(f"using {f.name} found in {f.parent} (put it in DATA_INBOX to keep it for the next sessions)")
        unpack_to = Path(os.environ.get("CIPHERQR_UNPACK_DIR") or (Path(st.cfg.root).parent / "DATA_INBOX_UNPACKED"))
        unpacked = acquisition.unpack_inbox(inbox, unpack_to, extra_files=stray)
        deep = inbox + [Path(u["folder"]) for u in unpacked if u.get("folder")]
        found = acquisition.discover_local_files(dirs, deep_dirs=deep)
        for did, folders in acquisition.find_dataset_folders(deep, exclude=st.cfg.lake).items():
            found.setdefault(did, folders)
        for did, srcs in (local_sources or {}).items():
            for src in ([srcs] if isinstance(srcs, (str, Path)) else list(srcs)):
                if Path(src).is_file() and Path(src) not in found.get(did, []):
                    found.setdefault(did, []).append(Path(src))
        r["local_files_found"] = {k: [p.name for p in v] for k, v in found.items()}
        print("dataset files found on this machine:", r["local_files_found"] or "none")
        inv = acquisition.inventory(deep, found, unpacked)
        (st.cfg.lake / "00_REGISTRY").mkdir(parents=True, exist_ok=True)
        inv.to_csv(st.cfg.lake / "00_REGISTRY" / "inbox_inventory.csv", index=False)
        r["inbox_inventory"] = {"archives": int((inv.kind == "archive").sum()), "used": int(inv.dataset.astype(bool).sum()),
                                "not_used": int(inv.status.str.startswith("not used").sum()),
                                "archives_not_unpacked": int(inv.status.str.startswith("NOT UNPACKED").sum())}
        prof = st.cfg.profile
        status = acquisition.acquire(st.cfg.root, ids, allow_network=st.cfg.allow_network_downloads, local_files=found,
                                     max_rows=prof.max_samples_per_dataset,
                                     bench_per_rate=None if prof.name == "FULL_RESEARCH" else (5 if prof.name == "SMOKE" else 60))
        r["dataset_status"] = status
        st.acq_status = status
        save_json(status, st.cfg.lake / "00_REGISTRY" / "acquisition_status.json")
        print(json.dumps(status, indent=1))
        ver = ProvenanceStore(st.cfg.root).verify_all()
        r["integrity_ok"] = bool(ver.ok.all()) if len(ver) else None
        ver.to_csv(st.cfg.lake / "11_CHECKSUMS" / "integrity_verification.csv", index=False)
    return st


def stage_harmonize(st):
    with st.reg.run("E02_harmonize", resume=False, critical=True) as r:
        lim = st.cfg.profile.max_samples_per_dataset
        df, dark = harmonize.load_trad_chehab(st.cfg.root, st.decoders, limit=lim)
        harmonize.save_layer(df, st.cfg.root, "bronze", "D03_trad_chehab")
        np.save(st.cfg.lake / "03_SILVER" / "trad_dark.npy", dark)
        r["n_raw"] = len(df)
        r["decode_rate"] = float(df.payload.notna().mean())
        st.df_raw, st.dark_raw = df, dark
        st.external = {}
        for did, pat in [("D02", "*_projected.parquet"), ("D05", "*.csv"), ("D06", "PhiUSIIL*.csv"),
                         ("D12", "test_projected.parquet"), ("D13", "*_projected.parquet")]:
            base = st.cfg.lake / "01_RAW_IMMUTABLE" / RG.get(did)["lake_dir"]
            files = sorted(base.rglob(pat))[:2]
            if did == "D05" and base.exists():
                full = sorted(base.rglob("dataset_url.csv"))
                if full:
                    files = full[:1]
                    print(f"[external D05] PhishVN open tier: using {full[0].relative_to(base)} (the full record table)")
                else:
                    files, cands = harmonize.pick_url_tables(base, "*.csv", k=2)
                    print(f"[external D05] usable tables: " + ", ".join(f"{c['file']} ({c['rows']:,} rows, label '{c['label_col']}'"
                          + (", annotation" if c["annotation_table"] else "") + ")" for c in cands) + f" -> using {[f.name for f in files]}")
            if did == "D02" and len(files) < 2:
                user = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".csv", ".parquet")
                              and not p.stem.endswith("_projected"))[:2]
                files = user or files
            for p in files:
                key = f"{did}:{p.stem}"
                if did == "D02" and not p.stem.endswith("_projected"):
                    key = f"D02:{'test' if 'test' in p.stem.lower() else 'train'}_{p.stem}"
                try:
                    st.external[key] = harmonize.load_url_table(p, did, limit=lim and max(lim, 5000))
                except Exception as e:
                    print(f"[external {did}] {p.name}: {e}")
        jl = sorted((st.cfg.lake / "01_RAW_IMMUTABLE" / RG.get("D14")["lake_dir"]).rglob("data_*.json"))
        if jl:
            try:
                st.external["D14:ebbu2017"] = harmonize.load_url_lists(jl, "D14", limit=lim and max(lim, 5000))
            except Exception as e:
                print(f"[external D14] {e}")
        r["external_sets"] = {k: len(v) for k, v in st.external.items()}
        st.public_qr = {}
        for did in ("D15", "D16"):
            base = st.cfg.lake / "01_RAW_IMMUTABLE" / RG.get(did)["lake_dir"]
            if not (base.exists() and any(p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp") for p in base.rglob("*"))):
                continue
            try:
                pdf, px, pex = harmonize.load_qr_image_folder(st.cfg.root, did, st.decoders, limit=lim)
                if len(pdf):
                    harmonize.save_layer(pdf, st.cfg.root, "bronze", f"{did}_public_qr")
                    np.save(st.cfg.lake / "03_SILVER" / f"{did}_public_qr.npy", px)
                    pex.to_csv(st.cfg.lake / "03_SILVER" / f"{did}_public_qr_images.csv", index=False)
                    st.public_qr[did] = (pdf, px, pex)
            except Exception as e:
                print(f"[public QR {did}] {type(e).__name__}: {e}")
        r["public_qr_sets"] = {k: {"images": len(v[0]), "decoded": int(v[0].payload.notna().sum()),
                                   "classes": {str(c): int(n) for c, n in v[0].harmonized_label.value_counts().sort_index().items()},
                                   "payload_notes": {str(a): int(b) for a, b in v[2].payload_note.value_counts().items()}}
                               for k, v in st.public_qr.items()}
        if st.public_qr:
            print("public QR-image datasets (E36):", json.dumps(r["public_qr_sets"]))
    return st


def verify_payload_ground_truth(payload, dark):
    """N3 — independent verification: re-encode the decoded payload at the symbol's version with each candidate
    generator / ECC / mask and require a module-exact match. Returns (verified, generator, ecc, mask)."""
    import qrcode
    import segno
    v = (dark.shape[0] - 17) // 4
    ecmap = {"L": qrcode.constants.ERROR_CORRECT_L, "M": qrcode.constants.ERROR_CORRECT_M,
             "Q": qrcode.constants.ERROR_CORRECT_Q, "H": qrcode.constants.ERROR_CORRECT_H}
    for ecc in "LMQH":
        for mask in range(8):
            try:
                q = qrcode.QRCode(version=v, error_correction=ecmap[ecc], border=0, mask_pattern=mask)
                q.add_data(payload)
                q.make(fit=False)
                if np.array_equal(np.array(q.get_matrix(), bool), dark):
                    return True, "python-qrcode", ecc, mask
            except Exception:
                break
        for mask in range(8):
            try:
                q = segno.make_qr(payload, error=ecc.lower(), version=v, mask=mask, boost_error=False)
                if np.array_equal(np.array(list(q.matrix_iter(border=0)), bool), dark):
                    return True, "segno", ecc, mask
            except Exception:
                break
    return False, None, None, None


def stage_audit_split(st):
    cfg = st.cfg
    with st.reg.run("E03_data_audit", resume=False, critical=True) as r:
        df, dark = st.df_raw.copy(), st.dark_raw
        n_ver = len(df) if cfg.profile.name not in ("SMOKE",) else min(len(df), 600)
        from .parallel import chunked, pmap, verify_chunk
        vres = [v_ for part in pmap(verify_chunk, [(list(df.payload.values[a:b]), dark[a:b]) for a, b in chunked(n_ver, 500)],
                                    st.hw["n_jobs"]) for v_ in part]
        ver = np.array([v_[0] for v_ in vres])
        r["payload_reencode_verified_rate"] = float(ver.mean())
        df["qr_mask"] = pd.Series([v_[3] for v_ in vres] + [None] * (len(df) - n_ver), index=df.index, dtype="float")
        gens = pd.Series([v_[1] for v_ in vres]).value_counts().to_dict()
        if gens:
            df.loc[df.index[:n_ver][ver], "generator_id"] = [v_[1] for v_ in vres if v_[0]]
        df["payload_len"] = df.payload.str.len()
        eda = {
            "n": len(df), "class_counts": df.harmonized_label.value_counts().to_dict(),
            "payload_types": df.payload_type.value_counts().to_dict(),
            "qr_versions": df.qr_version.value_counts().to_dict(), "qr_ecc": df.qr_ecc.value_counts(dropna=False).to_dict(),
            "decode_rate": float(df.payload.notna().mean()),
            "payload_len_by_class": df.groupby("harmonized_label").payload_len.describe().round(2).to_dict(),
            "timestamps_available": bool(df.collection_timestamp.notna().any()),
            "campaign_ids_available": bool(df.campaign_id.notna().any()),
            "n_unique_domains_by_class": {int(k): int(v.nunique()) for k, v in df.groupby("harmonized_label").registrable_domain},
            "payload_reencode_verified_rate": r["payload_reencode_verified_rate"], "n_reencode_checked": int(n_ver),
            "verified_generator_counts": gens,
            "mask_pattern_by_class": df.groupby("harmonized_label").qr_mask.value_counts().unstack(fill_value=0).to_dict() if n_ver else {},
        }
        dups = leakage.exact_and_near_duplicates(df, dark if cfg.profile.name != "SMOKE" else dark[:800])
        dups.to_parquet(_res(st, "data_audit", "duplicates.parquet"), index=False)
        eda["n_exact_dup_groups"] = int(dups.type.str.startswith("exact").sum()) if len(dups) else 0
        eda["n_near_dup_pairs"] = int((dups.type == "near_phash").sum()) if len(dups) else 0
        clean, removed = leakage.resolve_duplicates(df)
        removed.to_parquet(_res(st, "leakage", "removed_duplicates.parquet"), index=False)
        clean = harmonize.quarantine(clean, cfg.root, "D03")
        eda["n_after_dedup"] = len(clean)
        save_json(eda, _res(st, "data_audit", "eda_D03.json"))
        st.eda = eda
        r.update({k: eda[k] for k in ("n", "n_after_dedup", "decode_rate")})
    with st.reg.run("E04_leakage_split", resume=False, critical=True) as r:
        seed = cfg.profile.seeds[0]
        split, groups = leakage.grouped_split(clean, seed=seed)
        clean["assigned_split"] = split.values
        clean["group_id"] = groups
        om = leakage.assert_no_leakage(clean)
        om.to_csv(_res(st, "leakage", "overlap_matrix.csv"), index=False)
        stats_ = clean.groupby("assigned_split").agg(n=("sample_id", "size"), pos_rate=("harmonized_label", "mean"),
                                                     n_groups=("group_id", "nunique"), n_domains=("registrable_domain", "nunique"))
        stats_.to_csv(_res(st, "leakage", "split_statistics.csv"))
        dom = clean.groupby("domain_key").assigned_split.nunique()
        pd.DataFrame({"domains_in_multiple_splits": [int((dom > 1).sum())]}).to_csv(_res(st, "leakage", "domain_overlap_report.csv"), index=False)
        frozen = leakage.freeze_splits(clean, cfg.root, "D03")
        save_json({"assertions_passed": True, "overlap_nonzero": int(om.n_overlap.sum()), "frozen": frozen,
                   "group_keys": leakage.GROUP_KEYS, "temporal_claims_allowed": False,
                   "reason_temporal": "D03 has no reliable timestamps"}, _res(st, "leakage", "leakage_audit.json"))
        save_json(frozen, cfg.lake / "09_MANIFESTS" / "frozen_split_hashes.json")
        rnd = pd.Series(np.random.default_rng(seed).choice(leakage.SPLITS, len(clean), p=list(leakage.DEFAULT_ALLOC.values())), index=clean.index)
        r["diagnostic_random_split_domain_overlap"] = int(leakage.overlap_matrix(clean.assign(assigned_split=rnd)).query("key=='domain_key'").n_overlap.sum())
        r["shared_hosting_regdomains_across_splits"] = int((clean.groupby("registrable_domain").assigned_split.nunique() > 1).sum())
        r["split_sizes"] = stats_.n.to_dict()
        idx = clean.index.values
        st.df = clean.reset_index(drop=True)
        st.dark = dark[idx]
        st.manifest_hash = manifest_hash(st.df)
        harmonize.save_layer(st.df, cfg.root, "gold", "D03_trad_chehab")
        st.df[["sample_id", "assigned_split", "source_dataset", "harmonized_label", "group_id"]].to_parquet(
            cfg.lake / "09_MANIFESTS" / "sample_manifest.parquet", index=False)
        print(stats_)
    return st


def stage_features(st):
    with st.reg.run("E05_features", resume=False, critical=True) as r:
        cfg0 = RenderConfig(generator="matrix", module_px=4, border=4)
        st.img_orig = LazyRenders(st.dark, cfg0)
        st.X64 = np.stack([to_model_input(st.img_orig[i]) for i in range(len(st.dark))])[:, None].astype(np.float32)
        st.struct = np.stack([FE.qr_structural_features(m) for m in st.dark])
        st.pix = FE.pixel_features(st.X64[:, 0], 32)
        st.lex = FE.lexical_matrix(st.df.payload.values)
        st.y = st.df.harmonized_label.values.astype(int)
        st.L = st.df.payload_len.values.astype(float)
        st.grp = st.df.group_id.values
        st.idx = {s: np.where(st.df.assigned_split.values == s)[0] for s in leakage.SPLITS}
        r["shapes"] = {"X64": st.X64.shape, "struct": st.struct.shape, "pix": st.pix.shape, "lex": st.lex.shape}
        ex_idx = np.r_[np.where(st.y == 0)[0][:4], np.where(st.y == 1)[0][:4]]
        _arrays(st, "data", L=st.L, y=st.y, split=st.df.assigned_split.values.astype(str),
                mask=st.df.qr_mask.fillna(-1).values if "qr_mask" in st.df else np.full(len(st.y), -1),
                ptype=st.df.payload_type.values.astype(str), struct=st.struct, struct_names=np.array(FE.STRUCT_NAMES),
                examples=st.X64[ex_idx, 0], examples_y=st.y[ex_idx])
    return st


def stage_baselines(st):
    from .models import (CharCNN, CharTransformer, Head, VisualCNN, classical_zoo, fit_predict_proba, predict_torch, train_torch)
    tr, va, te = st.idx["train"], st.idx["validation"], st.idx["test_internal"]
    y = st.y
    st.preds = {}
    rows = []
    feats = {"lexical": st.lex, "pixel32": st.pix, "qr_metadata_only": st.struct}
    with st.reg.run("E06_classical_baselines", resume=False, critical=True) as r:
        for fname, X in feats.items():
            for mname, model in classical_zoo(st.cfg.profile.seeds[0], n_jobs=st.hw["n_jobs"]).items():
                if fname == "pixel32" and mname in ("MLP", "LinearSVM") and st.cfg.profile.name == "SMOKE":
                    continue
                try:
                    (pva, pte), tinfo = fit_predict_proba(model, X[tr], y[tr], [X[va], X[te]])
                except Exception as e:
                    rows.append({"features": fname, "model": mname, "status": f"FAILED {e}"[:120]})
                    continue
                key = f"{fname}|{mname}"
                st.preds[key] = {"val": pva, "test": pte}
                thr = MT.threshold_at_fpr(y[va], pva, 0.01)
                c = MT.classification(y[te], pte)
                rows.append({"features": fname, "model": mname, "status": "COMPLETED", "val_auc": MT.classification(y[va], pva)["roc_auc"],
                             **{k: c[k] for k in ("roc_auc", "pr_auc", "f1", "mcc", "brier", "ece")},
                             "recall@1%FPR(dev-thr)": MT.recall_at_fixed_fpr(y[te], pte, thr)["recall_test"],
                             "achieved_fpr": MT.recall_at_fixed_fpr(y[te], pte, thr)["achieved_fpr_test"], **tinfo})
        from sklearn.linear_model import LogisticRegression
        vec = FE.char_tfidf(st.df.payload.values[tr])
        Xc = vec.transform(st.df.payload.fillna("").values)
        lr = LogisticRegression(max_iter=3000, C=4.0).fit(Xc[tr], y[tr])
        pva, pte = lr.predict_proba(Xc[va])[:, 1], lr.predict_proba(Xc[te])[:, 1]
        st.preds["char_tfidf|LogReg"] = {"val": pva, "test": pte}
        st.tfidf, st.tfidf_lr = vec, lr
        c = MT.classification(y[te], pte)
        rows.append({"features": "char_tfidf_2-5", "model": "LogReg", "status": "COMPLETED", "val_auc": MT.classification(y[va], pva)["roc_auc"],
                     **{k: c[k] for k in ("roc_auc", "pr_auc", "f1", "mcc", "brier", "ece")}})
        res_len, p_len = SC.length_only_probe(st.L[tr], y[tr], st.L[te], y[te])
        st.preds["length_only|LogReg"] = {"test": p_len, "val": SC.length_only_probe(st.L[tr], y[tr], st.L[va], y[va])[1]}
        rows.append({"features": "payload_length_only", "model": "LogReg", "status": "COMPLETED", "roc_auc": res_len["auc"]})
        r["n_models"] = len(rows)
    with st.reg.run("E07_deep_baselines", resume=False, critical=True) as r:
        chars = FE.encode_chars(st.df.payload.values, 200)
        st.chars = chars
        pos_w = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for name, mk, X in [("CharCNN", lambda: Head(CharCNN()), chars), ("CharTransformer", lambda: Head(CharTransformer()), chars),
                            ("VisualCNN", lambda: Head(VisualCNN()), st.X64)]:
            pv_s, pt_s, aucs = [], [], []
            for seed in st.cfg.profile.seeds:
                set_seed(seed)
                m, hist = train_torch(mk(), X[tr], y[tr], X[va], y[va], epochs=st.cfg.profile.epochs, device=st.cfg.device, bs=st.hw["batch"],
                                      seed=seed, pos_weight=pos_w)
                pv, pt = predict_torch(m, X[va], device=st.cfg.device), predict_torch(m, X[te], device=st.cfg.device)
                pv_s.append(pv); pt_s.append(pt); aucs.append(MT.classification(y[te], pt)["roc_auc"])
                pd.DataFrame(hist).to_csv(_res(st, "baselines", f"history_{name}_s{seed}.csv"), index=False)
                if seed == st.cfg.profile.seeds[0]:
                    import torch
                    torch.save(m.state_dict(), st.cfg.p(f"05_MODELS/{name}_s{seed}.pt"))
                    setattr(st, f"model_{name}", m)
            st.preds[f"{name}|torch"] = {"val": np.mean(pv_s, 0), "test": np.mean(pt_s, 0), "test_per_seed": pt_s}
            c = MT.classification(y[te], np.mean(pt_s, 0))
            rows.append({"features": "image64" if name == "VisualCNN" else "chars", "model": name, "status": "COMPLETED",
                         "val_auc": MT.classification(y[va], np.mean(pv_s, 0))["roc_auc"],
                         **{k: c[k] for k in ("roc_auc", "pr_auc", "f1", "mcc", "brier", "ece")},
                         "seed_auc_mean": float(np.mean(aucs)), "seed_auc_std": float(np.std(aucs)), "n_seeds": len(aucs)})
        try:
            from sklearn.linear_model import LogisticRegression as _LR
            from .models import pretrained_text_embeddings
            E = pretrained_text_embeddings(list(st.df.payload.fillna("").values), device=st.cfg.device)
            lrm = _LR(max_iter=2000).fit(E[tr], y[tr])
            st.preds["MiniLM_frozen|LogReg"] = {"val": lrm.predict_proba(E[va])[:, 1], "test": lrm.predict_proba(E[te])[:, 1]}
            rows.append({"features": "multilingual_MiniLM_frozen", "model": "LogReg", "status": "COMPLETED",
                         "roc_auc": MT.classification(y[te], st.preds["MiniLM_frozen|LogReg"]["test"])["roc_auc"]})
        except Exception as e:
            rows.append({"features": "multilingual_MiniLM_frozen", "model": "LogReg", "status": f"NOT_RUN ({type(e).__name__}: model/library unavailable)"})
        from .models import fit_fusion_weights, late_fusion, stacking
        pa = [st.preds["char_tfidf|LogReg"], st.preds["VisualCNN|torch"]]
        rows.append({"features": "fusion", "model": "mean_prob", "status": "COMPLETED",
                     "roc_auc": MT.classification(y[te], late_fusion([p["test"] for p in pa]))["roc_auc"]})
        w = fit_fusion_weights([p["val"] for p in pa], y[va])
        rows.append({"features": "fusion", "model": f"weighted_prob(w={w.round(2).tolist()})", "status": "COMPLETED",
                     "roc_auc": MT.classification(y[te], late_fusion([p["test"] for p in pa], w))["roc_auc"]})
        stk = stacking([p["val"] for p in pa], y[va])
        Z = np.vstack([p["test"] for p in pa]).T
        pst = stk.predict_proba(np.log(np.clip(Z, 1e-6, 1)) - np.log(np.clip(1 - Z, 1e-6, 1)))[:, 1]
        st.preds["fusion|stacking"] = {"test": pst}
        rows.append({"features": "fusion", "model": "stacking_LR", "status": "COMPLETED", "roc_auc": MT.classification(y[te], pst)["roc_auc"]})
        r["status_ok"] = True
    tab = pd.DataFrame(rows)
    tab["profile"] = st.cfg.profile.name
    tab.to_csv(_res(st, "baselines", "baseline_results.csv"), index=False)
    st.results["baselines"] = tab
    np.savez_compressed(_res(st, "baselines", "raw_predictions_test.npz"),
                        **{k.replace("|", "__"): v["test"] for k, v in st.preds.items()}, y_test=y[te],
                        sample_ids=st.df.sample_id.values[te])
    return st


def _score_visual(st, X):
    from .models import predict_torch
    return predict_torch(st.model_VisualCNN, X, device=st.cfg.device)


def stage_cfbench_shortcut(st):
    y, tr, va, te = st.y, st.idx["train"], st.idx["validation"], st.idx["test_internal"]
    nv = st.cfg.profile.cf_variants_per_payload
    with st.reg.run("E08_cfqrbench", resume=False, critical=True) as r:
        from .parallel import chunked, pmap, twins_chunk

        def par_twins(sub, nvar, heldout):
            parts = pmap(twins_chunk, [(sub.iloc[a:b], nvar, heldout) for a, b in chunked(len(sub), 400)], st.hw["n_jobs"])
            m_ = pd.concat([p_[0] for p_ in parts], ignore_index=True) if parts else pd.DataFrame()
            return m_, [im for p_ in parts for im in p_[1]]
        mans, imgs = [], []
        for split in ("train", "validation", "test_internal"):
            sub = st.df.iloc[st.idx[split]]
            if split == "train" and st.cfg.profile.name == "SMOKE":
                sub = sub.sample(min(len(sub), 500), random_state=0)
            m, ims = par_twins(sub, nv, False)
            if split != "train" and len(m):
                m = pd.concat([m, cfbench.semantic_changing_pairs(m)], ignore_index=True)
            mans.append(m); imgs += ims
        mh, imh = par_twins(st.df.iloc[te], 1, True)
        man = pd.concat(mans + [mh], ignore_index=True)
        all_imgs = imgs + imh
        sp = man[man.pair_type.eq("semantic_preserving") & man.status.eq("OK")].copy()
        sp["heldout_style"] = sp.heldout_style.astype(bool)
        ok_pos = [i for i in range(len(all_imgs)) if all_imgs[i] is not None]
        img_rows = man.index[man.status.isin(["OK"]) | man.status.str.startswith("ENCODE_FAIL")].tolist()
        img_map = {row: all_imgs[k] for k, row in enumerate(img_rows) if k < len(all_imgs)}
        st.cf_man = man
        st.cf_X = {row: im[None].astype(np.float32) for row, im in img_map.items() if im is not None}
        cfbench.releasable_manifest(man).to_parquet(st.cfg.lake / "06_COUNTERFACTUAL" / "cfqrbench_manifest.parquet", index=False)
        bs = cfbench.benchmark_stats(man)
        bs.to_csv(_res(st, "counterfactual", "cfqrbench_stats.csv"), index=False)
        r.update({"n_twins": int(len(sp)), "decode_success": float(sp.extraction_success.mean()),
                  "exact_payload": float(sp.extraction_exact.mean()), "n_semantic_changing_pairs": int(man.pair_type.eq("semantic_changing").sum())})
    with st.reg.run("E09_shortcut_audit", resume=False) as r:
        out = {}
        pid2pos = {sid: i for i, sid in enumerate(st.df.sample_id.values)}
        p_vis_all = _score_visual(st, st.X64)
        st.p_vis_all = p_vis_all
        for tag, cond in [("in_style", ~sp.heldout_style), ("heldout_style", sp.heldout_style)]:
            rows = sp[cond & sp.assigned_split.eq("test_internal")]
            rows = rows[rows.index.isin(st.cf_X.keys())]
            if not len(rows):
                continue
            Xcf = np.stack([st.cf_X[i] for i in rows.index])
            par = np.array([pid2pos[p] for p in rows.parent_sample_id])
            p_cf = _score_visual(st, Xcf)
            out[f"visualcnn_{tag}"] = {**MT.counterfactual_instability(p_vis_all[par], p_cf),
                                       "auc_on_twins": MT.classification(y[par], p_cf)["roc_auc"],
                                       "auc_on_parents": MT.classification(y[par], p_vis_all[par])["roc_auc"], "n": len(rows)}
            fac = {}
            for f in ["z_generator", "z_error", "z_module_px", "z_jpeg_quality"]:
                fac[f] = {str(k): float(np.mean(np.abs(p_vis_all[par][rows[f].values == k] - p_cf[rows[f].values == k])))
                          for k in rows[f].unique()}
            out[f"visualcnn_{tag}_cis_by_factor"] = fac
            _arrays(st, f"twins_{tag}", p_parent=p_vis_all[par], p_twin=p_cf, y=y[par],
                    gen=rows.z_generator.values.astype(str), ecc=rows.z_error.values.astype(str),
                    examples_parent=st.X64[par[:6], 0], examples_twin=Xcf[:6, 0])
        mres, _ = SC.metadata_only_probe(st.struct[tr], y[tr], st.struct[te], y[te], FE.STRUCT_NAMES)
        out["metadata_only"] = mres
        if "qr_mask" in st.df.columns and st.df.qr_mask.notna().any():
            mk = np.eye(9)[st.df.qr_mask.fillna(8).astype(int).values]
            M2 = np.c_[st.struct, mk]
            out["metadata_plus_mask"] = SC.metadata_only_probe(M2[tr], y[tr], M2[te], y[te], FE.STRUCT_NAMES + [f"mask{k}" for k in range(9)])[0]
            out["mask_only_auc"] = SC.metadata_only_probe(mk[tr], y[tr], mk[te], y[te], [f"mask{k}" for k in range(9)])[0]["auc"]
        out["length_only"] = SC.length_only_probe(st.L[tr], y[tr], st.L[te], y[te])[0]
        out["N1_length_leakage_probe"] = SC.payload_length_leakage_probe(st.pix[tr], st.L[tr], st.pix[te], st.L[te])[0]
        for kind, fn in [("binned", SC.length_matched_indices), ("exact", SC.exact_length_matched_indices)]:
            m_idx = fn(st.L[te], y[te])
            if len(m_idx) > 30:
                sel = te[m_idx]
                out[f"length_matched_{kind}"] = {
                    "n": int(len(sel)),
                    "visualcnn_auc": MT.classification(y[sel], p_vis_all[sel])["roc_auc"],
                    "pixel_lgbm_auc": MT.classification(y[sel], st.preds.get("pixel32|LightGBM", st.preds["pixel32|RandomForest"])["test"][m_idx])["roc_auc"],
                    "url_tfidf_auc": MT.classification(y[sel], st.preds["char_tfidf|LogReg"]["test"][m_idx])["roc_auc"],
                    "length_only_auc": MT.classification(y[sel], st.preds["length_only|LogReg"]["test"][m_idx])["roc_auc"] if len(np.unique(st.L[sel])) > 1 else 0.5,
                }
        q = pd.qcut(st.L[te], 5, labels=False, duplicates="drop")
        cg = SC.conditional_gap(y[te], p_vis_all[te], q).assign(model="VisualCNN")
        cg2 = SC.conditional_gap(y[te], st.preds["char_tfidf|LogReg"]["test"], q).assign(model="char_tfidf_LR")
        pd.concat([cg, cg2]).to_csv(_res(st, "counterfactual", "conditional_gap_by_length.csv"), index=False)
        from sklearn.linear_model import LogisticRegression

        def fp(X, yy):
            m_ = LogisticRegression(max_iter=500, C=0.1).fit(X[: len(tr)], yy[: len(tr)])
            return y[te], m_.predict_proba(X[len(tr):])[:, 1]
        Xp = np.r_[st.pix[tr], st.pix[te]]
        yp = np.r_[y[tr], y[te]]
        out["label_permutation_pixelLR"] = ST.label_permutation_test(lambda X, yy: fp(X, yy), Xp, yp, n_perm=5 if st.cfg.profile.name == "SMOKE" else 20)
        sub = te[: min(len(te), 600)]
        po, pc = SC.canonical_rerender_test(lambda X: _score_visual(st, X[:, None]), st.df.payload.values[sub], st.dark[sub])
        out["N2_canonical_rerender"] = {**MT.counterfactual_instability(po, pc), "auc_orig": MT.classification(y[sub], po)["roc_auc"],
                                        "auc_canonical": MT.classification(y[sub], pc)["roc_auc"], "n": int(len(sub))}
        Xsrc = np.r_[st.pix[sub], FE.pixel_features(np.stack([to_model_input(cfbench.make_qr(p, RenderConfig())[1]) for p in st.df.payload.values[sub]]), 32)]
        out["generator_predictability"] = SC.source_predictability(Xsrc, np.r_[np.zeros(len(sub)), np.ones(len(sub))])
        out["C9_conditional_visual_utility"] = SC.conditional_visual_utility(
            y[te], st.preds["char_tfidf|LogReg"]["test"], p_vis_all[te], st.grp[te], n_iter=st.cfg.profile.bootstrap_iters // 2)
        _arrays(st, "visual_test", p_vis=p_vis_all[te], y=y[te], L=st.L[te], p_url=st.preds["char_tfidf|LogReg"]["test"])
        save_json(out, _res(st, "counterfactual", "shortcut_audit.json"))
        st.results["shortcut"] = out
        r["summary"] = {k: v for k, v in out.items() if k in ("length_only", "metadata_only", "N1_length_leakage_probe")}
    return st


def stage_decoders(st):
    y, tr, te = st.y, st.idx["train"], st.idx["test_internal"]
    n = st.cfg.profile.robustness_subset or len(te)
    rng = np.random.default_rng(0)
    with st.reg.run("E10_decoder_reliability", resume=False, critical=True) as r:
        rows, feats_dev, corr_dev, feats_te, corr_te = [], [], [], [], []
        for split, pool in (("train", tr), ("test_internal", te)):
            sel = rng.choice(pool, min(n // 2 if split == "train" else n, len(pool)), replace=False)
            for i in sel:
                kind = rng.choice(["none"] + extras.CORRUPTIONS)
                sev = int(rng.integers(1, 6))
                img = st.img_orig[i] if kind == "none" else extras.corrupt(st.img_orig[i], kind, sev, seed=int(i))
                res = D.run_all(img, st.decoders)
                f = D.reliability_features(res, img)
                truth = st.df.payload.values[i]
                for rr in res:
                    rows.append({"split": split, "sample": int(i), "corruption": kind, "severity": sev if kind != "none" else 0,
                                 "decoder": rr.decoder_id, "success": rr.success, "exact": rr.payload == truth,
                                 "incorrect_decode": rr.success and rr.payload != truth, "latency_ms": rr.latency_ms})
                (feats_dev if split == "train" else feats_te).append(f)
                (corr_dev if split == "train" else corr_te).append(f["consensus_payload"] == truth)
        dr = pd.DataFrame(rows)
        dr.to_parquet(_res(st, "decoder_reliability", "decoder_runs.parquet"), index=False)
        perf = dr[dr.split == "test_internal"].groupby("decoder").agg(decode_success=("success", "mean"), exact=("exact", "mean"),
                                                                      incorrect=("incorrect_decode", "mean"),
                                                                      latency_p50=("latency_ms", "median"),
                                                                      latency_p95=("latency_ms", lambda x: np.quantile(x, .95)))
        perf.to_csv(_res(st, "decoder_reliability", "decoder_performance.csv"))
        dr.groupby(["decoder", "corruption", "severity"]).exact.mean().reset_index().to_csv(
            _res(st, "decoder_reliability", "decoder_vs_degradation.csv"), index=False)
        est = D.train_reliability_estimator(feats_dev, np.array(corr_dev))
        st.rel_model = est
        Xr = np.stack([D.reliability_vector(f) for f in feats_te])
        p_rel = est.predict_proba(Xr)[:, 1]
        ct = np.array(corr_te).astype(int)
        heur = np.array([f["agreement"] * f["success_rate"] for f in feats_te])
        rel_res = {"learned": MT.calibration(ct, p_rel) | {"auc": MT.classification(ct, p_rel).get("roc_auc")},
                   "heuristic_agreement": MT.calibration(ct, heur) | {"auc": MT.classification(ct, heur).get("roc_auc")}}
        strat = []
        sel = rng.choice(te, min(300, len(te)), replace=False)
        for s_name in ["single", "sequential", "majority", "learned", "all"]:
            ok, calls, lat = [], [], []
            for i in sel:
                img = extras.corrupt(st.img_orig[i], "print_scan", 3, seed=int(i))
                t = time.perf_counter()
                d = D.decode_strategy(img, st.decoders, s_name, reliability_model=est)
                lat.append((time.perf_counter() - t) * 1e3)
                ok.append(d["payload"] == st.df.payload.values[i])
                calls.append(d["n_calls"])
            strat.append({"strategy": s_name, "exact_payload": float(np.mean(ok)), "mean_calls": float(np.mean(calls)),
                          "latency_p50_ms": float(np.median(lat)), "latency_p95_ms": float(np.quantile(lat, .95))})
        pd.DataFrame(strat).to_csv(_res(st, "decoder_reliability", "decoder_strategies.csv"), index=False)
        save_json(rel_res, _res(st, "decoder_reliability", "reliability_calibration.json"))
        r.update({"per_decoder": perf.round(4).to_dict(), "reliability": rel_res})
        st.results["decoders"] = {"perf": perf, "strategies": pd.DataFrame(strat), "reliability": rel_res}
        from .parallel import chunked, pmap, reliability_chunk
        st.relfeat = [f for part in pmap(reliability_chunk, [(st.dark[a:b],) for a, b in chunked(len(st.df), 500)], st.hw["n_jobs"]) for f in part]
        st.REL = np.stack([D.reliability_vector(f) for f in st.relfeat])
        st.rel_mu, st.rel_sd = st.REL[tr].mean(0), st.REL[tr].std(0) + 1e-6
        st.REL_scaled = scale_rel(st, st.REL)
    return st


def scale_rel(st, R):
    """Standardise reliability vectors with TRAIN statistics; clip so that indicator features that are constant in
    training (e.g. a decoder never run there) cannot explode."""
    mu = getattr(st, "rel_mu", st.REL[st.idx["train"]].mean(0))
    sd = getattr(st, "rel_sd", st.REL[st.idx["train"]].std(0) + 1e-6)
    z = (R - mu) / sd
    z[:, sd < 1e-4] = 0.0
    return z.astype(np.float32)


def _ciml_data(st, idx, img=None, chars=None, mask=None, rel=None):
    n = len(idx)
    m = np.ones((n, 4), np.float32) if mask is None else mask
    m[:, 2] = 0
    has_pay = st.df.payload.notna().values[idx]
    m[:, 1] *= has_pay
    return {"img": (st.X64[idx] if img is None else img).astype(np.float32),
            "chars": st.chars[idx] if chars is None else chars,
            "ctx": np.zeros((n, 512), np.float32),
            "meta": np.c_[has_pay.astype(np.float32), np.zeros((n, 7), np.float32)],
            "rel": (st.REL_scaled[idx] if rel is None else rel).astype(np.float32),
            "mask": m.astype(np.float32), "y": st.y[idx].astype(np.float32),
            "rel_target": np.array([f["consensus_payload"] == p for f, p in zip([st.relfeat[i] for i in idx], st.df.payload.values[idx])], np.float32),
            "group": np.clip(pd.qcut(st.L[idx], 4, labels=False, duplicates="drop"), 0, 3).astype(int)}


def stage_ciml(st):
    from .invariant import predict_ciml, risk_embedding, train_ciml
    y, tr, va, te = st.y, st.idx["train"], st.idx["validation"], st.idx["test_internal"]
    man = st.cf_man
    sp_tr = man[man.pair_type.eq("semantic_preserving") & man.status.eq("OK") & man.assigned_split.eq("train")]
    sp_tr = sp_tr[sp_tr.index.isin(st.cf_X.keys())]
    pid2pos = {sid: i for i, sid in enumerate(st.df.sample_id.values)}
    pairs = {"img_a": st.X64[[pid2pos[p] for p in sp_tr.parent_sample_id]].astype(np.float32),
             "img_b": np.stack([st.cf_X[i] for i in sp_tr.index]).astype(np.float32),
             "chars": st.chars[[pid2pos[p] for p in sp_tr.parent_sample_id]]}
    dtr, dva, dte = _ciml_data(st, tr), _ciml_data(st, va), _ciml_data(st, te)
    aug_pos = np.array([pid2pos[p] for p in sp_tr.parent_sample_id])
    daug = {k: np.concatenate([dtr[k], _ciml_data(st, aug_pos, img=pairs["img_b"])[k]]) for k in dtr}
    sp_te = man[man.pair_type.eq("semantic_preserving") & man.status.eq("OK") & man.assigned_split.eq("test_internal")]
    sp_te = sp_te[sp_te.index.isin(st.cf_X.keys())]
    par_te = np.array([pid2pos[p] for p in sp_te.parent_sample_id])
    dcf = _ciml_data(st, par_te, img=np.stack([st.cf_X[i] for i in sp_te.index]))
    held = sp_te.heldout_style.astype(bool).values
    variants = {
        "standard": dict(lam_inv=0, lam_con=0, lam_rel=0, modality_dropout=0.0),
        "augmentation": dict(lam_inv=0, lam_con=0, lam_rel=0, modality_dropout=0.0, _aug=True),
        "contrastive": dict(lam_inv=0, lam_con=0.1, lam_rel=0, modality_dropout=0.0),
        "group_dro_lengthbins": dict(lam_inv=0, lam_con=0, lam_rel=0, group_dro=True, modality_dropout=0.0),
        "ciml_invariant": dict(lam_inv=1.0, lam_con=0.1, lam_rel=0.0, modality_dropout=0.3),
        "ciml_reliability_aware": dict(lam_inv=1.0, lam_con=0.1, lam_rel=0.2, modality_dropout=0.3),
        "ciml_no_quality_sep": dict(lam_inv=1.0, lam_con=0.1, lam_rel=0.2, modality_dropout=0.3, use_quality_sep=False),
        "ciml_no_missing_mod_training": dict(lam_inv=1.0, lam_con=0.1, lam_rel=0.2, modality_dropout=0.0),
    }
    if st.cfg.profile.ciml_variants == "core":
        core = ["standard", "augmentation", "group_dro_lengthbins", "ciml_invariant", "ciml_reliability_aware"]
        skipped = [k for k in variants if k not in core]
        variants = {k: v for k, v in variants.items() if k in core}
        st.reg.set("E11b_ciml_ablation_variants", "NOT_RUN", reason=f"profile {st.cfg.profile.name} trains core variants only: {skipped}")
    elif st.cfg.profile.name not in ("SMOKE",):
        for lam in (0.1, 3.0):
            variants[f"ciml_lam_inv_{lam}"] = dict(lam_inv=lam, lam_con=0.1, lam_rel=0.2, modality_dropout=0.3)
    rows = []
    st.ciml = {}
    vis_only = np.array([1, 0, 0, 1], np.float32)
    with st.reg.run("E11_ciml", resume=False, critical=True) as r:
        for name, kw in variants.items():
            kw = dict(kw)
            aug = kw.pop("_aug", False)
            seeds = st.cfg.profile.seeds
            per = []
            for seed in seeds:
                net, hist = train_ciml(daug if aug else dtr, dva, cf_pairs=pairs, epochs=st.cfg.profile.ciml_epochs or st.cfg.profile.epochs, bs=st.hw["batch"],
                                       device=st.cfg.device, seed=seed, **kw)
                full_te = predict_ciml(net, dte, st.cfg.device)
                vis_te = predict_ciml(net, dte, st.cfg.device, mask_override=vis_only)
                vis_cf = predict_ciml(net, dcf, st.cfg.device, mask_override=vis_only)
                vis_par = predict_ciml(net, _ciml_data(st, par_te), st.cfg.device, mask_override=vis_only)
                emb_a = risk_embedding(net, dcf["img"][:256], st.cfg.device)
                emb_b = risk_embedding(net, st.X64[par_te[:256]].astype(np.float32), st.cfg.device)
                per.append({
                    "auc_full": MT.classification(y[te], full_te)["roc_auc"],
                    "auc_visual_only": MT.classification(y[te], vis_te)["roc_auc"],
                    "CIS_visual_in_style": MT.counterfactual_instability(vis_par[~held], vis_cf[~held])["CIS"] if (~held).any() else np.nan,
                    "CIS_visual_heldout": MT.counterfactual_instability(vis_par[held], vis_cf[held])["CIS"] if held.any() else np.nan,
                    "flip_visual_heldout": MT.counterfactual_instability(vis_par[held], vis_cf[held])["flip_rate"] if held.any() else np.nan,
                    "auc_visual_heldout_twins": MT.classification(y[par_te][held], vis_cf[held])["roc_auc"] if held.any() else np.nan,
                    "emb_dist_twins": float(np.linalg.norm(emb_a - emb_b, axis=1).mean()),
                    "ece_full": MT.ece(y[te], full_te)})
                if seed == seeds[0]:
                    st.ciml[name] = {"net": net, "full_te": full_te, "vis_te": vis_te}
                    _arrays(st, f"ciml_{name}", full_te=full_te, vis_te=vis_te, y=y[te], vis_par=vis_par, vis_cf=vis_cf,
                            held=held, emb_a=emb_a, emb_b=emb_b)
                    pd.DataFrame(hist).to_csv(_res(st, "invariant_learning", f"history_{name}.csv"), index=False)
            agg = pd.DataFrame(per)
            rows.append({"variant": name, **agg.mean().add_suffix("_mean").to_dict(), **agg.std().add_suffix("_std").to_dict(), "n_seeds": len(seeds)})
        tab = pd.DataFrame(rows)
        tab["profile"] = st.cfg.profile.name
        tab.to_csv(_res(st, "invariant_learning", "ciml_variants.csv"), index=False)
        st.results["ciml"] = tab
        import torch
        torch.save(st.ciml["ciml_reliability_aware"]["net"].state_dict(), st.cfg.p("05_MODELS/CIPHERNet_ciml_reliability_aware.pt"))
        r["best_visual_heldout_CIS"] = tab.sort_values("CIS_visual_heldout_mean").iloc[0][["variant", "CIS_visual_heldout_mean"]].to_dict()
    with st.reg.run("E12_missing_modalities", resume=False) as r:
        rows = []
        for name in [n for n in ("standard", "ciml_reliability_aware", "ciml_no_missing_mod_training") if n in st.ciml]:
            net = st.ciml[name]["net"]
            for mname, mk in {"all": [1, 1, 0, 1], "no_payload": [1, 0, 0, 1], "no_image": [0, 1, 0, 1], "none": [0, 0, 0, 1]}.items():
                p = predict_ciml(net, dte, st.cfg.device, mask_override=np.array(mk, np.float32))
                c = MT.classification(y[te], p)
                rows.append({"model": name, "mask": mname, "auc": c.get("roc_auc"), "brier": c["brier"], "ece": c["ece"]})
        mm = pd.DataFrame(rows)
        mm.to_csv(_res(st, "missing_modalities", "missing_modality_results.csv"), index=False)
        st.results["missing"] = mm
        r["rows"] = len(mm)
    return st


def stage_graph(st):
    from . import evidence_graph as EG
    y, va, cal, te = st.y, st.idx["validation"], st.idx["calibration"], st.idx["test_internal"]
    pv = {"val": st.p_vis_all[va], "test": st.p_vis_all[te]}
    pp = {"val": st.preds["char_tfidf|LogReg"]["val"], "test": st.preds["char_tfidf|LogReg"]["test"]}
    rel_hat = st.rel_model.predict_proba(st.REL)[:, 1]

    def graphs(idx, split):
        out, samples = [], []
        for k, i in enumerate(idx):
            s = {"p_visual": float(pv[split][k]), "p_payload": float(pp[split][k]), "payload": st.df.payload.values[i],
                 "regdomain": st.df.registrable_domain.values[i], "context_text": "", "rel": st.relfeat[i],
                 "rel_hat": float(rel_hat[i]), "mask": [1, int(isinstance(st.df.payload.values[i], str)), 0, 1]}
            out.append(EG.build_graph(s))
            samples.append(s)
        return out, samples
    with st.reg.run("E13_evidence_graph", resume=False) as r:
        gv, sv = graphs(va, "val")
        gt, stt = graphs(te, "test")
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(va))
        a, b = perm[: int(.7 * len(va))], perm[int(.7 * len(va)):]
        yv = y[va]
        res = {}
        p_rule = np.array([EG.rule_based_score(s, *g) for s, g in zip(stt, gt)])
        res["rule_based"] = p_rule
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        Tv = np.stack([EG.graph_tabular(*g) for g in gv])
        Tt = np.stack([EG.graph_tabular(*g) for g in gt])
        res["tabular_contradiction_GBM"] = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Tv, yv).predict_proba(Tt)[:, 1]
        res["mlp_evidence_fusion"] = MLPClassifier((64,), max_iter=500, random_state=0, early_stopping=True).fit(Tv, yv).predict_proba(Tt)[:, 1]
        lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        res["concat_logit_LR"] = LogisticRegression().fit(np.c_[lo(pv["val"]), lo(pp["val"])], yv).predict_proba(np.c_[lo(pv["test"]), lo(pp["test"])])[:, 1]
        gat = EG.train_gat([gv[i] for i in a], yv[a], [gv[i] for i in b], yv[b], epochs=15 if st.cfg.profile.name == "SMOKE" else 40)
        res["relational_GAT"], alpha = EG.predict_gat(gat, gt)
        rows = []
        for k, p in res.items():
            c = MT.classification(y[te], p)
            ci = ST.grouped_bootstrap_ci(lambda yy, pp_: MT.classification(yy, pp_)["roc_auc"], y[te], p, st.grp[te], n_iter=200)
            rows.append({"model": k, "auc": c["roc_auc"], "auc_lo": ci["lo"], "auc_hi": ci["hi"], "f1": c["f1"], "brier": c["brier"]})
        tab = pd.DataFrame(rows)
        dl = ST.delong(y[te], res["relational_GAT"], res["concat_logit_LR"])
        bt = ST.paired_bootstrap_diff(lambda yy, p_: MT.classification(yy, p_)["roc_auc"], y[te], res["relational_GAT"], res["concat_logit_LR"], st.grp[te],
                                      n_iter=max(2000, st.cfg.profile.bootstrap_iters))
        etype = pd.Series([t for g in gt for *_, t in g[1]]).value_counts().to_dict()
        tab.to_csv(_res(st, "evidence_graph", "graph_vs_fusion.csv"), index=False)
        save_json({"delong_gat_vs_concat": dl, "paired_bootstrap_gat_minus_concat": bt, "edge_type_counts_test": etype,
                   "note": "No context modality in D03: claimed-org edges come from brand tokens inside the payload only."},
                  _res(st, "evidence_graph", "graph_significance.json"))
        st.results["graph"] = tab
        st.graph_preds = res
        r.update({"auc": tab.set_index("model").auc.round(4).to_dict(), "gat_vs_concat": bt})
    return st


def stage_acquisition_selective(st):
    from . import acquisition_policy as AP
    from .invariant import predict_ciml
    y, va, cal, te = st.y, st.idx["validation"], st.idx["calibration"], st.idx["test_internal"]
    net = st.ciml["ciml_reliability_aware"]["net"]
    data = {s: _ciml_data(st, st.idx[s]) for s in ("validation", "calibration", "test_internal")}
    P = {s: AP.precompute_state_probs(lambda m, d=data[s]: predict_ciml(net, d, st.cfg.device, mask_override=m), len(st.idx[s]))
         for s in data}
    avail = {s: np.c_[np.ones(len(st.idx[s])), data[s]["mask"][:, 1], np.zeros(len(st.idx[s]))].astype(int) for s in data}
    i0 = te[:200]
    t = time.perf_counter(); [D.decode_strategy(st.img_orig[i], st.decoders[:1], "single") for i in i0]; t_dec = (time.perf_counter() - t) / len(i0) * 1e3
    from .models import predict_torch
    t = time.perf_counter(); predict_torch(st.model_VisualCNN, st.X64[i0], device=st.cfg.device); t_vis = (time.perf_counter() - t) / len(i0) * 1e3
    costs_ms = {"decode_payload": t_dec, "visual_model": t_vis, "context_ocr": 150.0}
    cost_note = {"context_ocr": "NOMINAL 150 ms (OCR engine not benchmarked in this run; D03 has no context)"}
    unit = max(costs_ms.values())
    costs = {k: v / unit for k, v in costs_ms.items()}
    with st.reg.run("E14_selective_calibration", resume=False) as r:
        pf_cal, pf_te = P["calibration"]["111"], P["test_internal"]["111"]
        rows = []
        for cname in SEL.CALIBRATORS:
            C = SEL.CALIBRATORS[cname]
            pc = C().fit(pf_cal, y[cal]).transform(pf_te) if C else pf_te
            rows.append({"calibrator": cname, **MT.calibration(y[te], pc), "aurc": MT.aurc(y[te], pc),
                         **{f"cov@risk{a}": MT.coverage_at_risk(y[te], pc, a) for a in (0.005, 0.01, 0.02, 0.05)}})
        calib = pd.DataFrame(rows)
        calib.to_csv(_res(st, "calibration", "calibrators.csv"), index=False)
        rows = []
        for method in ("confidence", "conformal", "crc", "ltt"):
            for a in (0.005, 0.01, 0.02, 0.05):
                eng = SEL.SelectiveEngine(method, alpha_fn=a, alpha_fp=max(a, 0.02), conf=1 - a * 5).fit(pf_cal, y[cal])
                d = eng.decide(pf_te, data["test_internal"]["mask"])
                sd = MT.selective_decisions(y[te], d)
                rows.append({"method": method, "alpha": a, **sd,
                             "crc_target_violated": (method == "crc") and sd["missed_phish_per_scan"] > a,
                             "ltt_target_violated": (method == "ltt") and sd["n_allow"] > 0 and sd["fn_among_allowed"] > a})
        selt = pd.DataFrame(rows)
        selt.to_csv(_res(st, "selective_prediction", "selective_results.csv"), index=False)
        eng = SEL.SelectiveEngine("crc", 0.01, 0.02).fit(pf_cal, y[cal])
        none_mask = np.zeros_like(data["test_internal"]["mask"])
        r["all_missing_abstain_rate"] = float((eng.decide(pf_te, none_mask) == "ABSTAIN").mean())
        cov, risk = MT.risk_coverage(y[te], pf_te)
        np.savez(_res(st, "selective_prediction", "risk_coverage_full.npz"), cov=cov, risk=risk)
        d01 = SEL.SelectiveEngine("crc", 0.01, 0.02).fit(pf_cal, y[cal]).decide(pf_te, data["test_internal"]["mask"])
        _arrays(st, "selective", p_full=pf_te, p_cal_full=pf_cal, y=y[te], y_cal=y[cal], decisions_crc_001=d01.astype(str),
                **{f"p_state_{k}": v for k, v in P["test_internal"].items()})
        st.results["selective"] = selt
        st.results["calibration"] = calib
        st.engine = eng
        st.P, st.data_sets, st.costs, st.costs_ms = P, data, costs, costs_ms
    with st.reg.run("E15_progressive_acquisition", resume=False) as r:
        temps = {k: SEL.TemperatureScaler().fit(P["calibration"][k], y[cal]) for k in P["calibration"]}
        Pc = {sp: {k: temps[k].transform(v) for k, v in P[sp].items()} for sp in P}
        engines = {k: SEL.SelectiveEngine("crc", 0.01, 0.02, calibrator="none").fit(Pc["calibration"][k], y[cal]) for k in Pc["calibration"]}
        global_engine = SEL.SelectiveEngine("crc", 0.01, 0.02, calibrator="temperature").fit(P["calibration"]["111"], y[cal])

        class StateEngine:
            def decide(self, p, masks):
                out = np.empty(len(p), dtype=object)
                for k, eng_ in engines.items():
                    sel = np.all(masks[:, :3] == np.array(list(map(int, k))), 1)
                    if sel.any():
                        out[sel] = eng_.decide(p[sel], masks[sel])
                return out
        se = StateEngine()
        qhat = {k: SEL.conformal_quantile(Pc["calibration"][k], y[cal], 0.05) for k in Pc["calibration"]}
        rows, traces_out = [], {}
        voi_policies = [AP.VoIPolicy(lam=lam).fit(Pc["validation"], y[va], avail["validation"]) for lam in (0.0, 0.05, 0.2, 1.0, 3.0)]
        vis_first = ("visual_model", "decode_payload", "context_ocr")
        pols = [AP.FixedOrder(), AP.FixedOrder(vis_first), AP.RandomOrder(0), AP.ConfidenceCascade(0.9), AP.ConfidenceCascade(0.97, order=vis_first),
                AP.EntropyCascade(0.3, order=vis_first), AP.VoIPolicy(greedy=True)] + voi_policies + \
               [AP.ConformalStopping(qhat, AP.FixedOrder(vis_first)), AP.ConformalStopping(qhat, AP.FixedOrder())]
        pols[-2].name, pols[-1].name = "conformal_stopping(visual-first)", "conformal_stopping(decode-first)"
        for budget in (np.inf, costs["visual_model"] + 1e-9, costs["decode_payload"] + 1e-9):
            for pol in pols:
                res = pol.run(Pc["test_internal"], avail["test_internal"], costs, budget=budget)
                name = pol.name + (f"(λ={pol.lam})" if isinstance(pol, AP.VoIPolicy) and not pol.greedy else "")
                ev = AP.evaluate_policy(res, y[te], se)
                ev["bayes_cost"] = float(AP.realized_loss(res["p"], y[te]).mean())
                rows.append({"policy": name, "budget": "inf" if np.isinf(budget) else str(round(budget, 4)), **ev})
                if np.isinf(budget):
                    traces_out[name] = res["traces"][:50]
        av_te = avail["test_internal"]
        full_states = [tuple(int(v) for v in a) for a in av_te]
        st_full = {"p": np.array([Pc["test_internal"][AP.state_key(s_)][i] for i, s_ in enumerate(full_states)]),
                   "cost": np.array([sum(costs[a] for a, bits in AP.ACTIONS.items() if any(b and v for b, v in zip(bits, s_))) for s_ in full_states]),
                   "states": full_states, "traces": [list(AP.ACTION_NAMES)] * len(te)}
        ev = AP.evaluate_policy(st_full, y[te], se)
        ev["bayes_cost"] = float(AP.realized_loss(st_full["p"], y[te]).mean())
        rows.append({"policy": "static_full_fusion", "budget": "inf", **ev})
        vis_mask = np.tile(np.array([1, 0, 0, 1], np.float32), (len(te), 1))
        d_glob = global_engine.decide(P["test_internal"]["100"], vis_mask)
        d_state = engines["100"].decide(Pc["test_internal"]["100"], vis_mask)
        n5 = {"global_calibration_visual_only": MT.selective_decisions(y[te], d_glob),
              "state_conditional_visual_only": MT.selective_decisions(y[te], d_state)}
        tab = pd.DataFrame(rows)
        tab["profile"] = st.cfg.profile.name
        tab.to_csv(_res(st, "progressive_acquisition", "policies.csv"), index=False)
        front = AP.pareto_front(tab[tab.budget == "inf"].to_dict("records"), y="bayes_cost")
        save_json({"costs_ms_measured": costs_ms, "cost_notes": cost_note, "cost_model": {"c_fn": AP.C_FN, "c_fp": AP.C_FP, "c_abstain": AP.C_ABS},
                   "pareto_front_bayes_cost": front, "N5_state_conditional_calibration": n5, "sample_traces": traces_out},
                  _res(st, "progressive_acquisition", "pareto_and_traces.json"))
        st.results["acquisition"] = tab
        st.results["N5"] = n5
        r["n_policies"] = len(tab)
    return st


def stage_robustness_prevalence(st):
    from .invariant import predict_ciml
    y, va, te = st.y, st.idx["validation"], st.idx["test_internal"]
    net = st.ciml["ciml_reliability_aware"]["net"]
    n = min(len(te), st.cfg.profile.robustness_subset or len(te))
    sel = te[:n]
    with st.reg.run("E16_robustness", resume=False) as r:
        rows = []
        for kind in ["none"] + extras.CORRUPTIONS:
            for sev in ([0] if kind == "none" else [1, 3, 5]):
                from .parallel import chunked, pmap, robust_chunk
                parts = pmap(robust_chunk, [(st.dark[sel[a:b]], list(st.df.payload.values[sel[a:b]]), kind, sev, sel[a:b])
                                            for a, b in chunked(len(sel), 100)], st.hw["n_jobs"])
                X = np.concatenate([p_[0] for p_ in parts]); got = np.concatenate([p_[1] for p_ in parts])
                exact = np.concatenate([p_[2] for p_ in parts]); pays = [x for p_ in parts for x in p_[3]]
                relv = np.concatenate([p_[4] for p_ in parts])
                dd = _ciml_data(st, sel, img=X.astype(np.float32), chars=FE.encode_chars(pays, 200), rel=scale_rel(st, relv))
                dd["mask"][:, 1] = got.astype(np.float32)
                p = predict_ciml(net, dd, st.cfg.device)
                pv = _score_visual(st, X)
                d_ = st.engine.decide(p, dd["mask"])
                c = MT.classification(y[sel], p)
                rows.append({"corruption": kind, "severity": sev, "decode_success": got.mean(), "exact_payload": exact.mean(),
                             "ciml_auc": c.get("roc_auc"), "ciml_brier": c["brier"], "visualcnn_auc": MT.classification(y[sel], pv).get("roc_auc"),
                             **{f"sel_{k}": v for k, v in MT.selective_decisions(y[sel], d_).items() if k in ("coverage", "selective_risk", "fn_among_allowed")}})
        rob = pd.DataFrame(rows)
        rob.to_csv(_res(st, "robustness", "robustness.csv"), index=False)
        st.results["robustness"] = rob
        r["n_conditions"] = len(rob)
    with st.reg.run("E17_prevalence", resume=False) as r:
        rows = []
        for name, key in [("char_tfidf_LR", "char_tfidf|LogReg"), ("VisualCNN", "VisualCNN|torch")]:
            pv_, pt_ = st.preds[key]["val"], st.preds[key]["test"]
            for fpr in (0.001, 0.01, 0.05):
                thr = MT.threshold_at_fpr(y[va], pv_, fpr)
                c = MT.classification(y[te], pt_, thr)
                for row in MT.prevalence_adjusted(c["recall"], max(c["fpr"], 1e-6)):
                    rows.append({"model": name, "target_fpr_dev": fpr, "achieved_fpr_test": c["fpr"], "tpr_test": c["recall"], **row})
        prev = pd.DataFrame(rows)
        prev.to_csv(_res(st, "prevalence", "prevalence_scenarios.csv"), index=False)
        st.results["prevalence"] = prev
        r["note"] = "SIMULATED prevalence scenarios; the corpus itself is ~balanced"
    return st


def stage_external(st):
    with st.reg.run("E18_external_url_tests", resume=False) as r:
        if not st.external:
            r["status"] = "BLOCKED"
            r["reason"] = "no external URL corpus present (D02/D05/D06 not acquired in this environment)"
            return st
        rows = []
        for name, ext in st.external.items():
            ext = ext[ext.harmonized_label.isin([0, 1]) & ext.payload_type.eq("URL")]
            dev_dom = set(st.df.registrable_domain.dropna())
            ext = ext[~ext.canonical_url_sha256.isin(set(st.df.canonical_url_sha256.dropna()))]
            ext_d = ext[~ext.registrable_domain.isin(dev_dom)]
            for subset, E in [("url_disjoint", ext), ("domain_disjoint", ext_d)]:
                if len(E) < 50 or E.harmonized_label.nunique() < 2:
                    continue
                p = st.tfidf_lr.predict_proba(st.tfidf.transform(E.payload.values))[:, 1]
                c = MT.classification(E.harmonized_label.values, p)
                rows.append({"external_set": name, "subset": subset, "protocol": "zero_shot_frozen", "n": len(E), **{k: c.get(k) for k in ("roc_auc", "pr_auc", "f1", "mcc", "ece")}})
                if E.collection_timestamp.notna().any() and name.startswith(("D02", "D05")):
                    ts = pd.to_datetime(E.collection_timestamp, errors="coerce", utc=True)
                    for per, g in E.groupby(ts.dt.to_period("Q").astype(str)):
                        if len(g) > 50 and g.harmonized_label.nunique() == 2:
                            pp = st.tfidf_lr.predict_proba(st.tfidf.transform(g.payload.values))[:, 1]
                            rows.append({"external_set": name, "subset": f"temporal_{per}", "protocol": "zero_shot_frozen", "n": len(g),
                                         "roc_auc": MT.classification(g.harmonized_label.values, pp).get("roc_auc")})
        pd.DataFrame(rows).to_csv(_res(st, "external_test", "external_url_results.csv"), index=False)
        r["rows"] = len(rows)
    return st


def stage_stats_xai_extras(st):
    from .invariant import predict_ciml
    y, tr, va, cal, te = st.y, st.idx["train"], st.idx["validation"], st.idx["calibration"], st.idx["test_internal"]
    g = st.grp[te]
    auc = lambda yy, p: MT.classification(yy, p)["roc_auc"]
    with st.reg.run("E19_statistics", resume=False) as r:
        keys = {"char_tfidf_LR": "char_tfidf|LogReg", "lexical_LGBM": "lexical|LightGBM", "pixel_LGBM": "pixel32|LightGBM",
                "VisualCNN": "VisualCNN|torch", "CharCNN": "CharCNN|torch", "metadata_LGBM": "qr_metadata_only|LightGBM",
                "length_only": "length_only|LogReg"}
        keys = {k: v for k, v in keys.items() if v in st.preds}
        ci = {k: ST.grouped_bootstrap_ci(auc, y[te], st.preds[v]["test"], g, n_iter=st.cfg.profile.bootstrap_iters) for k, v in keys.items()}
        ci["CIML_full"] = ST.grouped_bootstrap_ci(auc, y[te], st.ciml["ciml_reliability_aware"]["full_te"], g, n_iter=st.cfg.profile.bootstrap_iters)
        comps = {"CIML_vs_charTFIDF": (st.ciml["ciml_reliability_aware"]["full_te"], st.preds["char_tfidf|LogReg"]["test"]),
                 "VisualCNN_vs_lengthonly": (st.preds["VisualCNN|torch"]["test"], st.preds["length_only|LogReg"]["test"]),
                 "CIMLvisual_vs_standardvisual": (st.ciml["ciml_reliability_aware"]["vis_te"], st.ciml["standard"]["vis_te"])}
        pb = {k: ST.paired_bootstrap_diff(auc, y[te], a, b, g, n_iter=st.cfg.profile.bootstrap_iters) for k, (a, b) in comps.items()}
        mc = {k: ST.mcnemar(y[te], (a >= .5).astype(int), (b >= .5).astype(int)) for k, (a, b) in comps.items()}
        dl = {k: ST.delong(y[te], a, b) for k, (a, b) in comps.items()}
        holm_p = ST.holm({k: v["p_bootstrap"] for k, v in pb.items()})
        seedvar = {}
        if "test_per_seed" in st.preds["VisualCNN|torch"]:
            seedvar["VisualCNN_auc"] = ST.seed_variability([auc(y[te], p) for p in st.preds["VisualCNN|torch"]["test_per_seed"]])
        out = {"auc_ci_grouped": ci, "paired_bootstrap": pb, "mcnemar": mc, "delong_independence_assumed": dl,
               "holm_adjusted_p": holm_p, "seed_variability": seedvar, "resampling_unit": "leakage group (payload/domain)"}
        save_json(out, _res(st, "statistical_tests", "statistics.json"))
        st.results["stats"] = out
        r["holm"] = holm_p
    with st.reg.run("E20_explainability", resume=False) as r:
        import torch
        net = st.ciml["ciml_reliability_aware"]["net"]
        dte = _ciml_data(st, te)
        base = dte["mask"].copy()

        def pm(m):
            d = dict(dte)
            d["mask"] = m.astype(np.float32)
            return predict_ciml(net, d, st.cfg.device)
        att = extras.modality_attribution(pm, base)
        faith = extras.deletion_faithfulness(pm, att, base)
        m = st.model_VisualCNN.eval()
        dev = next(m.parameters()).device
        x = torch.tensor(st.X64[te[:64]], device=dev, requires_grad=True)
        baseline = torch.ones_like(x)
        steps = 24
        grads = []
        for a in np.linspace(0, 1, steps):
            xi = (baseline + a * (x - baseline)).detach().requires_grad_(True)
            torch.sigmoid(m(xi)).sum().backward()
            grads.append(xi.grad.detach().cpu().numpy())
        ig = (x.detach().cpu().numpy() - baseline.cpu().numpy()) * np.mean(grads, 0)
        np.save(_res(st, "explainability", "integrated_gradients_visualcnn.npy"), ig)
        from .features import function_pattern_mask
        fm = function_pattern_mask(st.dark.shape[1])
        import cv2
        fm64 = cv2.resize(np.pad(fm, 0).astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
        mass = np.abs(ig[:, 0]).reshape(len(ig), -1)
        frac_fn = float((np.abs(ig[:, 0])[:, fm64].sum(1) / mass.sum(1)).mean())
        from sklearn.inspection import permutation_importance
        try:
            import shap
            shap_status = "available"
        except Exception:
            shap_status = "not installed -> permutation importance used"
        from lightgbm import LGBMClassifier
        lg = LGBMClassifier(n_estimators=300, verbose=-1, random_state=0).fit(st.lex[tr], y[tr])
        pi = permutation_importance(lg, st.lex[te], y[te], scoring="roc_auc", n_repeats=5, random_state=0)
        from .urlutils import LEXICAL_FEATURE_NAMES
        imp = pd.DataFrame({"feature": LEXICAL_FEATURE_NAMES, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
        imp.to_csv(_res(st, "explainability", "lexical_permutation_importance.csv"), index=False)
        d, why, pc = st.engine.decide(st.ciml["ciml_reliability_aware"]["full_te"], base, reasons=True)
        reps = [extras.evidence_report(st.df.sample_id.values[i], base[k][:3].tolist(), {kk: st.relfeat[i][kk] for kk in ("agreement", "success_rate", "n_success")},
                                       st.ciml["ciml_reliability_aware"]["full_te"][k], pc[k], d[k], why[k], ["visual_model", "decode_payload"],
                                       "CIPHERNet_ciml_reliability_aware", 0.0, payload_type=st.df.payload_type.values[i]) for k, i in enumerate(te[:100])]
        extras.dump_jsonl(reps, _res(st, "explainability", "evidence_reports.jsonl"))
        out = {"modality_attribution_mean": dict(zip(["image", "payload", "context"], att.mean(0).round(4).tolist())),
               "deletion_faithfulness": faith, "ig_fraction_on_function_patterns": frac_fn,
               "function_pattern_area_fraction": float(fm64.mean()), "shap_status": shap_status}
        save_json(out, _res(st, "explainability", "xai_summary.json"))
        st.results["xai"] = out
        r["faithful"] = faith["faithful"]
    with st.reg.run("E21_extras_C10_C11_C14_C17", resume=False) as r:
        dte = _ciml_data(st, te)
        out = {"C10_availability_bias": extras.availability_bias_audit(dte["mask"][:, :3], y[te])}
        rng = np.random.default_rng(0)
        am = dte["mask"][:, :3].copy()
        am[rng.random(len(am)) < .3, 1] = 0
        out["C10_artificial_masking"] = extras.availability_bias_audit(am, y[te])
        members = np.stack([st.ciml[k]["full_te"] for k in ("ciml_reliability_aware", "ciml_invariant", "standard")])
        from .invariant import risk_embedding
        e_tr = risk_embedding(st.ciml["ciml_reliability_aware"]["net"], st.X64[tr[:2000]].astype(np.float32), st.cfg.device)
        e_te = risk_embedding(st.ciml["ciml_reliability_aware"]["net"], st.X64[te].astype(np.float32), st.cfg.device)
        ood = extras.mahalanobis_ood(e_tr, e_te)
        rel_hat = st.rel_model.predict_proba(st.REL[te])[:, 1]
        qimg = np.clip(np.array([st.relfeat[i]["bimodality"] for i in te]), 0, 1)
        dec = extras.risk_decomposition(members, rel_hat, qimg, ood, np.zeros(len(te)))
        err = ((members.mean(0) >= .5) != y[te]).astype(int)
        out["C11_decomposition_auc_for_errors"] = {k: (MT.classification(err, v).get("roc_auc") if err.sum() and err.sum() < len(err) else None)
                                                    for k, v in dec.items() if np.std(v) > 0}
        Xs_tr, Xs_te = np.c_[st.lex[tr], st.pix[tr]], np.c_[st.lex[te], st.pix[te]]
        teacher_tr = predict_ciml(st.ciml["ciml_reliability_aware"]["net"], _ciml_data(st, tr), st.cfg.device)
        ps, info = extras.distill(teacher_tr, Xs_tr, Xs_te, "logreg")
        out["C14_distillation"] = {"student_auc": MT.classification(y[te], ps)["roc_auc"], "student_ece": MT.ece(y[te], ps),
                                   "teacher_auc": MT.classification(y[te], st.ciml["ciml_reliability_aware"]["full_te"])["roc_auc"], **info}
        man = st.cf_man
        held = man[man.pair_type.eq("semantic_preserving") & man.heldout_style.eq(True) & man.status.eq("OK")]
        held = held[held.index.isin(st.cf_X.keys())]
        if len(held):
            p_h = _score_visual(st, np.stack([st.cf_X[i] for i in held.index]))
            out["C17_drift_psi"] = extras.drift_report({"visual_score": st.p_vis_all[te]}, {"visual_score": p_h})
        out["N4_routing"] = st.df.payload_type.map(extras.route_payload).value_counts().to_dict()
        save_json(out, _res(st, "final_summary", "supporting_contributions.json"))
        st.results["extras"] = out
        r["ok"] = True
    with st.reg.run("E22_computational_cost", resume=False) as r:
        import os
        import torch
        rows = []
        X = st.X64[te[:256]]
        for name, m in [("VisualCNN", st.model_VisualCNN), ("CharCNN", st.model_CharCNN)]:
            dev = next(m.parameters()).device
            inp = (torch.tensor(X) if name == "VisualCNN" else torch.tensor(st.chars[te[:256]])).to(dev)
            m.eval()
            lat = []
            with torch.no_grad():
                for i in range(len(inp)):
                    t = time.perf_counter(); m(inp[i:i + 1])
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    lat.append((time.perf_counter() - t) * 1e3)
            p = st.cfg.p(f"05_MODELS/{name}_s{st.cfg.profile.seeds[0]}.pt")
            rows.append({"component": name, "p50_ms": np.median(lat), "p95_ms": np.quantile(lat, .95), "p99_ms": np.quantile(lat, .99),
                         "throughput_per_s": 1e3 / np.mean(lat), "params": sum(q.numel() for q in m.parameters()), "size_kb": os.path.getsize(p) / 1024 if p.exists() else None})
        lat = []
        for i in te[:200]:
            t = time.perf_counter(); D.decode_strategy(st.img_orig[i], st.decoders, "sequential"); lat.append((time.perf_counter() - t) * 1e3)
        rows.append({"component": "decoders_sequential", "p50_ms": np.median(lat), "p95_ms": np.quantile(lat, .95), "p99_ms": np.quantile(lat, .99), "throughput_per_s": 1e3 / np.mean(lat)})
        import psutil
        rows.append({"component": "process_peak_rss_mb", "p50_ms": None, "params": None, "size_kb": psutil.Process().memory_info().rss / 2**20 * 1024})
        try:
            import onnx
            import copy
            torch.onnx.export(copy.deepcopy(st.model_VisualCNN).cpu().eval(), torch.tensor(X[:1]), str(st.cfg.p("12_DEPLOYMENT/visualcnn.onnx")), opset_version=17)
            r["onnx"] = "exported"
        except Exception as e:
            r["onnx"] = f"NOT_RUN ({type(e).__name__})"
        pd.DataFrame(rows).to_csv(_res(st, "computational_cost", "latency_memory.csv"), index=False)
        st.results["cost"] = pd.DataFrame(rows)
    return st


def stage_large_scale(st):
    """Track B: large URL corpora -> label-independent QR rendering -> multi-seed CIPHERNet, calibration, external validation."""
    from .largescale import stage_large_scale as _run
    return _run(st)


def stage_novelty_plugins(st, only=None):
    """Runs every @novelty plugin (cipherqr.plugins): N7–N9 shipped, plus any idea the user registers."""
    from . import plugins
    st.results["plugins"] = plugins.run_plugins(st, only)
    for k, v in st.results["plugins"].items():
        print(k, v["verdict"], {kk: vv for kk, vv in v["result"].items() if isinstance(vv, (int, float))})
    return st


def stage_ablations(st):
    """Maps A00–A24 onto executed runs; rows without a matching executed experiment are NOT_RUN/NOT_APPLICABLE."""
    cm = st.results["ciml"].set_index("variant")
    b = st.results["baselines"].set_index(["features", "model"])
    acq = st.results["acquisition"]

    def g(v, col="auc_full_mean"):
        return float(cm.loc[v, col]) if v in cm.index else None
    rows = [
        ("A00", "Full CIPHER-QR (ciml_reliability_aware)", g("ciml_reliability_aware"), "COMPLETED"),
        ("A01", "w/o counterfactual invariance", g("contrastive"), "COMPLETED (contrastive-only variant)"),
        ("A02", "w/o contrastive", g("augmentation"), "COMPLETED (augmentation variant)"),
        ("A03", "w/o decoder reliability", g("ciml_invariant"), "COMPLETED (λ_rel=0)"),
        ("A04", "single decoder only", None, "see decoder_strategies.csv (C3)"),
        ("A05", "w/o visual modality", float(st.results["missing"].query("model=='ciml_reliability_aware' and mask=='no_image'").auc.iloc[0]), "COMPLETED"),
        ("A06", "w/o URL modality", float(st.results["missing"].query("model=='ciml_reliability_aware' and mask=='no_payload'").auc.iloc[0]), "COMPLETED"),
        ("A07", "w/o contextual modality", None, "NOT_APPLICABLE (no context in D03)"),
        ("A08", "w/o contradiction graph", float(st.results["graph"].set_index("model").loc["concat_logit_LR", "auc"]), "COMPLETED"),
        ("A09", "concatenation instead of graph", float(st.results["graph"].set_index("model").loc["concat_logit_LR", "auc"]), "COMPLETED"),
        ("A10", "static fusion instead of progressive", float(acq[acq.policy == "static_full_fusion"].auc.iloc[0]), "COMPLETED"),
        ("A11", "w/o uncertainty calibration", None, "see calibrators.csv (none vs temperature/platt/isotonic)"),
        ("A12", "w/o selective prediction", g("ciml_reliability_aware"), "COMPLETED (coverage=1)"),
        ("A13", "w/o missing-modality training", g("ciml_no_missing_mod_training"), "COMPLETED"),
        ("A14", "w/o evidence reliability weighting", g("ciml_invariant"), "COMPLETED"),
        ("A15", "w/o quality/risk separation", g("ciml_no_quality_sep"), "COMPLETED"),
        ("A16", "metadata-only model", float(b.loc[("qr_metadata_only", "LightGBM"), "roc_auc"]) if ("qr_metadata_only", "LightGBM") in b.index else None, "COMPLETED"),
        ("A17", "URL-only model", float(b.loc[("char_tfidf_2-5", "LogReg"), "roc_auc"]), "COMPLETED"),
        ("A18", "visual-only model", float(b.loc[("image64", "VisualCNN"), "roc_auc"]), "COMPLETED"),
        ("A19", "availability-only model", st.results["extras"]["C10_availability_bias"].get("availability_only_auc"), "COMPLETED"),
        ("A20", "full evidence, matched compute budget", None, "see policies.csv budget rows"),
        ("A21", "fixed acquisition order", float(acq[(acq.policy == "fixed[decode>visual>context]") & (acq.budget.astype(str) == "inf")].auc.iloc[0]), "COMPLETED"),
        ("A22", "random acquisition", float(acq[(acq.policy == "random") & (acq.budget.astype(str) == "inf")].auc.iloc[0]), "COMPLETED"),
        ("A23", "different counterfactual loss weights", None, "COMPLETED in STANDARD/FULL (ciml_lam_inv_*)" if any(cm.index.str.startswith("ciml_lam_inv")) else "NOT_RUN (SMOKE)"),
        ("A24", "different risk and cost budgets", None, "see policies.csv (λ and budget sweeps)"),
    ]
    tab = pd.DataFrame(rows, columns=["id", "ablation", "test_auc", "status"])
    tab.loc[tab.test_auc.isna() & tab.status.str.startswith("COMPLETED"), "status"] = f"NOT_RUN (variant not trained in profile {st.cfg.profile.name})"
    tab["visual_heldout_CIS"] = [g(v, "CIS_visual_heldout_mean") if v else None for v in
                                 ["ciml_reliability_aware", "contrastive", "augmentation", "ciml_invariant"] + [None] * 21]
    tab.to_csv(_res(st, "ablations", "ablations.csv"), index=False)
    st.results["ablations"] = tab
    return st


def stage_finalize(st):
    from . import figures, novelty
    try:
        eng = st.engine
        save_json({"T": float(getattr(eng.cal, "T", 1.0)) if eng.cal is not None else 1.0, "t_allow": float(eng.t_allow),
                   "t_block": float(eng.t_block), "method": "crc", "alpha_fn": eng.alpha_fn, "alpha_fp": eng.alpha_fp,
                   "rel_mu": st.rel_mu.tolist(), "rel_sd": st.rel_sd.tolist(), "rel_keys": D.REL_VEC_KEYS,
                   "decoders_for_reliability": st.decoder_ids[:2], "profile": st.cfg.profile.name}, st.cfg.p("12_DEPLOYMENT/engine.json"))
    except Exception as e:
        print("deployment export skipped:", e)
    novelty.update_from_results(st)
    with st.reg.run("E23_figures_tables", resume=False) as r:
        r["figures"] = figures.make_all(st)
        r["tables"] = figures.make_tables(st)
        save_json(r["figures"], st.cfg.p("08_FIGURES/figure_status.json"))
        save_json(r["tables"], st.cfg.p("09_TABLES/table_status.json"))
    summ = st.reg.summary()
    summ.to_csv(_res(st, "final_summary", "experiment_status.csv"), index=False)
    ready = "PILOT_RESULTS_ONLY" if st.cfg.profile.name == "SMOKE" else (
        "MAJOR_EXPERIMENTS_REQUIRED" if (summ.status.isin(["FAILED", "BLOCKED"]).any() or not st.external) else "SCIENTIFICALLY_COMPLETE")
    rep = {"profile": st.cfg.profile.name, "publication_readiness": ready, "incomplete": summ[summ.status != "COMPLETED"].to_dict("records"),
           "reasons": ["SMOKE profile is not publication grade"] if st.cfg.profile.name == "SMOKE" else
           (["external real-world corpora missing"] if not st.external else [])}
    save_json(rep, _res(st, "final_summary", "publication_readiness.json"))
    print(summ.to_string())
    print("READINESS:", ready)
    return st


def stage_governance(st):
    """08b — data contracts, N18 cross-source label consistency, Croissant, PROV-JSON, datasheets."""
    from .datacontracts import stage_governance as _g
    return _g(st)


def stage_real_world(st):
    """18c — Track C: PhreshPhish temporal test, N15 base-rate benchmarks, N16 drift, N17 brands, over-fitting control."""
    from .realworld import stage_real_world as _r
    return _r(st)


def stage_attachments(st):
    """18d — N21 provenance-shortcut audit of attachment-feature corpora (CIC-Trap4Phish feature tables, D01)."""
    from .attachments import run as _run
    from .realworld import set_verdicts
    with st.reg.run("E48_N21_attachment_provenance", resume=False) as r:
        out = _run(st.cfg.root, seed=st.cfg.profile.seeds[0] if st.cfg.profile.seeds else 42, n_boot=min(200, st.cfg.profile.bootstrap_iters))
        r.update({k: out.get(k) for k in ("verdict", "formats_audited", "formats_excluded", "reason") if out.get(k) is not None})
        if out.get("status") != "COMPLETED":
            r["status"] = "NOT_RUN"
        else:
            set_verdicts(st.cfg.root, {"N21": (out["verdict"], "attachments/n21_summary.json")})
        st.results["attachments"] = out
    return st


def stage_figures_v14(st):
    """21c — v1.4 figures F49–F57, tables T32–T37, LaTeX section on Track C (numbers injected from results)."""
    from . import figures_v14, paper_v14
    with st.reg.run("E45_figures_tables_v14", resume=False) as r:
        r["status_figures"] = figures_v14.make_all_v14(st)
        r["latex"] = paper_v14.write_sections(st.cfg.root)
    return st


def run_all(root, profile="SMOKE", allow_network=True, local_sources=None, acquire_ids=None):
    st = stage_setup(root, profile, allow_network)
    st = stage_acquire(st, acquire_ids, local_sources)
    for fn in (stage_harmonize, stage_audit_split, stage_governance, stage_features, stage_baselines, stage_decoders, stage_cfbench_shortcut,
               stage_novelty_plugins, stage_ciml, stage_graph, stage_acquisition_selective, stage_robustness_prevalence, stage_external,
               stage_large_scale, stage_real_world, stage_attachments, stage_stats_xai_extras, stage_ablations, stage_finalize,
               stage_figures_v14):
        t = time.perf_counter()
        st = fn(st)
        print(f"== {fn.__name__} done in {time.perf_counter() - t:.1f}s")
    return st
