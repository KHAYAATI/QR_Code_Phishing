"""Track B — large-scale, multi-seed training and external validation.

Data plan (automatic, from whatever the acquisition stage obtained):
  development (train / validation / calibration / internal test, grouped 65/15/10/10):
      PhreshPhish train split (D02)  >  PhiUSIIL (D06)  >  PhishVN (D05)  >  [sandbox harness: D03 URLs]
  external validation (model selection only, documented):  remaining URL corpora among D05 / D06, rendered in a HELD-OUT style
  external test (frozen, zero-shot):  PhreshPhish temporal test split (D02), Trad & Chehab REAL-generator QR codes (D03),
                                      CIC-Trap4Phish QR images (D01) when present
Every URL becomes a QR code whose rendering factors (generator, ECC, mask, module size, colours, JPEG, blur) are drawn from a
factorial design seeded by SHA256(payload) — independent of the label — which removes the fixed-version/mask shortcuts of corpora
such as D03. The QR VERSION is still forced by payload length (minimal version), so a residual length channel remains: it is
measured (E31 `version_by_label_corr`) instead of being assumed away. Exact-URL and domain
overlap with the development corpus is removed from every external set. Each seed trains CIPHERNet, is calibrated (temperature +
conformal risk control) on the calibration split and evaluated on every set; seeds are summarised (mean ± sd, t-CI) and ensembled.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as FE
from . import leakage
from . import metrics as MT
from . import selective as SEL
from .experiments import save_json
from .parallel import render_matrices_chunk, render_to_memmap, chunked, pmap


class Rows:
    """Row view over an array/memmap without copying (keeps the requested order)."""

    def __init__(self, a, rows):
        self.a, self.rows = a, np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        return np.asarray(self.a[self.rows[j]])

    @property
    def shape(self):
        return (len(self.rows),) + tuple(self.a.shape[1:])


def _clean_urls(df, cap=None, seed=0):
    d = df[df.harmonized_label.isin([0, 1]) & df.payload.notna() & df.payload_type.eq("URL")].copy()
    d = d[d.payload.str.len() <= 2000]
    if cap and len(d) > cap:
        d = pd.concat([g.sample(min(len(g), cap // 2), random_state=seed) for _, g in d.groupby("harmonized_label")])
    return d.reset_index(drop=True)


def cond_share(x, alpha):
    """Share of runs with conditional error <= alpha among runs where it is defined (something was allowed); NaN if none."""
    x = pd.Series(x).dropna()
    return float((x <= alpha).mean()) if len(x) else float("nan")


def gate_features(net, imgs, device="cpu", bs=512):
    """Shift-gate representation: risk embedding (style-INVARIANT by training) + quality embedding (style-sensitive)
    + 8x8 mean-pooled pixels (model-free). The risk embedding alone cannot see rendering shift: it is trained to ignore it."""
    import torch
    import torch.nn.functional as F
    from .models import to_batch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = to_batch(imgs, np.arange(i, min(i + bs, len(imgs))), device)
            parts = [net.vis_risk(x), F.adaptive_avg_pool2d(x, 8).flatten(1)]
            if getattr(net, "vis_quality", None) is not None:
                parts.insert(1, net.vis_quality(x))
            out.append(torch.cat(parts, 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def _merge_same_dataset(ext: dict, ids=("D13",)) -> dict:
    """v1.5: a corpus published as train+test files (D13) is ONE external corpus: evaluating its two files as two sets
    double-counts it in every external average."""
    out = dict(ext)
    for did in ids:
        ks = [k for k in out if k.split(":")[0] == did]
        if len(ks) > 1:
            out[f"{did}:all"] = pd.concat([out.pop(k) for k in ks], ignore_index=True)
    return out


def data_plan(st):
    ext = _merge_same_dataset(dict(getattr(st, "external", {}) or {}))
    dev_key = (next((k for k in ext if k.startswith("D02") and "train" in k), None) or next((k for k in ext if k.startswith("D06")), None)
               or next((k for k in ext if k.startswith("D14")), None) or next((k for k in ext if k.startswith("D05")), None))
    plan = {"harness": dev_key is None, "dev": dev_key or "D03 URLs (SANDBOX HARNESS — not a large corpus)",
            "external_validation": [], "external_test": []}
    if dev_key:
        dev = ext.pop(dev_key)
        plan["external_validation"] = [k for k in ext if k.startswith(("D05", "D06")) or k == "D12:test_projected"]
        plan["external_test"] = [k for k in ext if k.startswith(("D02", "D13", "D14"))] + ["D03:real_generator_qr"]
    else:
        dev = st.df.copy()
        plan["external_test"] = ["D03:real_generator_qr (same URLs as dev test split: generator-shift test only)"]
    return plan, dev, ext


def _fingerprint(*parts) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:20]


def _train_or_load(ckpt: Path, fp: str, build, train, device, legacy_ok: bool = False):
    """v1.5 resume: a re-run with the same data, seed and settings re-uses the saved weights instead of re-training
    (hours on the full corpora). Any change of data/split/epochs/seed/code version changes `fp` and forces training.
    legacy_ok: a v1.4 checkpoint (no fingerprint file) is adopted only when the previous run recorded the SAME frozen split
    hashes and the SAME configuration hash and profile (checked by the caller from the experiment registry)."""
    import torch
    meta = ckpt.with_suffix(".json")
    if legacy_ok and ckpt.exists() and not meta.exists():
        try:
            net = build().to(device)
            net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            net.eval()
            hp = ckpt.parent.parent.parent / "07_RESULTS" / "large_scale" / ckpt.name.replace("CIPHERNet_large_", "history_").replace(".pt", ".csv")
            hist = pd.read_csv(hp).to_dict("records") if hp.exists() else []
            meta.write_text(json.dumps({"fp": fp, "hist": hist, "adopted_from": "previous run with identical splits and config"},
                                       default=float), encoding="utf-8")
            print(f"  adopted {ckpt.name} from the previous run (identical frozen splits, config hash and profile)", flush=True)
            return net, hist, True
        except Exception as e:
            print(f"  legacy checkpoint {ckpt.name} not adoptable ({type(e).__name__}); re-training", flush=True)
    if ckpt.exists() and meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            if m.get("fp") == fp:
                net = build().to(device)
                net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                net.eval()
                print(f"  re-using {ckpt.name} (same data, seed and settings)", flush=True)
                return net, m.get("hist", []), True
        except Exception as e:
            print(f"  checkpoint {ckpt.name} not reusable ({type(e).__name__}); re-training", flush=True)
    net, hist = train()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ckpt)
    meta.write_text(json.dumps({"fp": fp, "hist": hist}, default=float), encoding="utf-8")
    return net, hist, False


def stage_large_scale(st, P_save=None):
    """v1.10: the device cache of rendered codes (models.to_batch) is emptied before and after the stage."""
    from .models import clear_device_cache
    clear_device_cache()
    try:
        return _stage_large_scale(st, P_save)
    finally:
        clear_device_cache()


def _stage_large_scale(st, P_save=None):
    from .experiments import save_json
    from .invariant import predict_ciml, train_ciml
    prof, root = st.cfg.profile, Path(st.cfg.root)
    R = root / "07_RESULTS" / "large_scale"
    R.mkdir(parents=True, exist_ok=True)
    silver = root / "01_DATA_LAKE" / "03_SILVER" / "large"
    silver.mkdir(parents=True, exist_ok=True)
    nj = st.hw["n_jobs"]
    seeds = prof.large_seeds or prof.seeds
    prev_e30 = dict(st.reg.data.get("E30_large_corpus_and_splits", {}) or {})
    prev_e33 = dict(st.reg.data.get("E33_large_multiseed", {}) or {})
    with st.reg.run("E30_large_corpus_and_splits", resume=False) as r:
        plan, dev_raw, ext = data_plan(st)
        dev = _clean_urls(dev_raw, prof.large_max_urls)
        dev, removed = leakage.resolve_duplicates(dev)
        split, groups = leakage.grouped_split(dev, seed=42)
        dev["assigned_split"], dev["group_id"] = split.values, groups
        leakage.assert_no_leakage(dev)
        frozen = leakage.freeze_splits(dev, root, "LARGE")
        dev_urls, dev_dom = set(dev.canonical_url_sha256.dropna()), set(dev.domain_key.dropna())
        sets, ov_rows = {}, []
        for k in plan["external_validation"] + [x for x in plan["external_test"] if not x.startswith("D03")]:
            cap = getattr(prof, "ext_max_urls", None) if k in plan["external_validation"] else prof.large_max_urls
            e = _clean_urls(ext[k], cap)
            leakage.add_domain_key(e)
            n0 = len(e)
            e = e[~e.canonical_url_sha256.isin(dev_urls)]
            n1 = len(e)
            e = e[~e.domain_key.isin(dev_dom)].reset_index(drop=True)
            ov_rows.append({"set": k, "n_before": n0, "removed_exact_url": n0 - n1, "removed_shared_domain": n1 - len(e), "n_after": len(e)})
            if len(e) >= 50 and e.harmonized_label.nunique() == 2:
                sets[k] = ("external_validation" if k in plan["external_validation"] else "external_test", e)
        d3 = st.df.copy()
        d3_idx = np.arange(len(d3))
        if plan["harness"]:
            d3_idx = np.where(dev.assigned_split.values == "test_internal")[0]
            d3_sub = dev.iloc[d3_idx]
            src_rows = d3.reset_index().set_index("sample_id").loc[d3_sub.sample_id, "index"].values
        else:
            leakage.add_domain_key(d3)
            keep = ~d3.canonical_url_sha256.isin(dev_urls) & ~d3.domain_key.isin(dev_dom)
            ov_rows.append({"set": "D03:real_generator_qr", "n_before": len(d3), "removed_exact_url": int((d3.canonical_url_sha256.isin(dev_urls)).sum()),
                            "removed_shared_domain": int((~keep).sum() - d3.canonical_url_sha256.isin(dev_urls).sum()), "n_after": int(keep.sum())})
            src_rows = np.where(keep.values)[0]
            d3_sub = d3.iloc[src_rows]
        pd.DataFrame(ov_rows, columns=["set", "n_before", "removed_exact_url", "removed_shared_domain", "n_after"]).to_csv(R / "cross_corpus_overlap.csv", index=False)
        r.update({"plan": plan, "n_dev": len(dev), "removed_duplicates": len(removed), "split_sizes": dev.assigned_split.value_counts().to_dict(),
                  "external_sets": {k: len(v[1]) for k, v in sets.items()}, "frozen": frozen})
        print("data plan:", json.dumps(plan, indent=1)); print("dev splits:", dev.assigned_split.value_counts().to_dict(), "| external:", {k: len(v[1]) for k, v in sets.items()})
    with st.reg.run("E31_large_render", resume=False) as r:
        t0 = time.perf_counter()
        dev_mm, dev_ok, dev_meta = render_to_memmap(list(dev.payload.values), silver / "dev.npy", nj, salt="large", heldout=False)
        tr_rows = np.where((dev.assigned_split.values == "train") & dev_ok)[0]
        rng = np.random.default_rng(0)
        pair_rows = np.sort(rng.choice(tr_rows, max(1, int(prof.large_pair_fraction * len(tr_rows))), replace=False))
        pair_mm, pair_ok, _ = render_to_memmap(list(dev.payload.values[pair_rows]), silver / "pairs.npy", nj, salt="pair", heldout=False)
        pair_rows, pair_mm_rows = pair_rows[pair_ok], np.where(pair_ok)[0]
        ext_mm = {}
        for k, (role, e) in sets.items():
            ext_mm[k] = render_to_memmap(list(e.payload.values), silver / f"{k.replace(':', '_')}.npy", nj, salt="ext", heldout=(role == "external_validation"))
        mats = st.dark[src_rows]
        x3 = np.concatenate(pmap(render_matrices_chunk, [(mats[a:b],) for a, b in chunked(len(mats), 1000)], nj)) if len(mats) else np.zeros((0, 1, 64, 64), np.uint8)
        np.save(silver / "d03_real.npy", x3)
        ext_mm["D03:real_generator_qr"] = (np.load(silver / "d03_real.npy", mmap_mode="r"), np.ones(len(x3), bool), [])
        sets["D03:real_generator_qr"] = ("external_test" if not plan["harness"] else "generator_shift_test", d3_sub.reset_index(drop=True))
        meta = pd.DataFrame(dev_meta, columns=["config_id", "generator", "ecc", "version"])
        v_min = meta.version.values[dev_ok]
        pad_v = int(np.quantile(v_min, 0.99)) if len(v_min) else None
        pad_mm, pad_ok, pad_meta = render_to_memmap(list(dev.payload.values), silver / "dev_padded.npy", nj, salt="large", heldout=False, pad_version=pad_v)
        pmeta = pd.DataFrame(pad_meta, columns=["config_id", "generator", "ecc", "version"])
        corr = lambda v: float(np.corrcoef(np.clip(v, 0, None), dev.harmonized_label)[0, 1]) if len(dev) > 2 and np.std(v) > 0 else 0.0
        r.update({"render_s": round(time.perf_counter() - t0, 1), "dev_encode_fail": int((~dev_ok).sum()), "n_pairs": int(len(pair_rows)),
                  "version_by_label_corr": corr(meta.version.values), "pad_version": pad_v,
                  "version_by_label_corr_padded": corr(pmeta.version.values), "share_padded_to_V": float((pmeta.version.values == pad_v).mean())})
        save_json({k: r[k] for k in ("version_by_label_corr", "version_by_label_corr_padded", "pad_version", "share_padded_to_V")}, R / "n14_version_padding_render.json")
        meta.assign(label=dev.harmonized_label.values, split=dev.assigned_split.values).to_parquet(R / "render_manifest.parquet", index=False)
    def ddict(frame, mm, ok):
        n = len(frame)
        chars = FE.encode_chars(frame.payload.values, 200).astype(np.int16)
        Z = lambda d: np.broadcast_to(np.zeros((1, d), np.float32), (n, d))
        mask = np.ones((n, 4), np.float32)
        mask[:, 2] = 0
        mask[~np.asarray(ok, bool), 0] = 0
        return {"img": mm, "chars": chars, "ctx": Z(512), "meta": np.c_[np.ones((n, 1), np.float32), np.zeros((n, 7), np.float32)],
                "rel": Z(len(__import__("cipherqr.decoders", fromlist=["x"]).REL_VEC_KEYS)), "mask": mask,
                "y": frame.harmonized_label.values.astype(np.float32), "rel_target": np.ones(n, np.float32)}

    def sub(d, rows):
        return {k: (Rows(v, rows) if k in ("img", "ctx", "rel") else np.asarray(v)[rows]) for k, v in d.items()}
    D = ddict(dev, dev_mm, dev_ok)
    idx = {s: np.where(dev.assigned_split.values == s)[0] for s in leakage.SPLITS}
    data = {s: sub(D, idx[s]) for s in leakage.SPLITS}
    eval_sets = {"internal_test": ("internal_test", data["test_internal"], dev.iloc[idx["test_internal"]])}
    for k, (role, e) in sets.items():
        mm, ok, _ = ext_mm[k]
        eval_sets[k] = (role, ddict(e, mm, ok), e)
    pairs = {"img_a": Rows(dev_mm, pair_rows), "img_b": Rows(pair_mm, pair_mm_rows)}
    with st.reg.run("E32_large_url_reference", resume=False) as r:
        from sklearn.linear_model import LogisticRegression
        vec = FE.char_tfidf_scalable(dev.payload.values[idx["train"]], max_features=200_000)
        lr = LogisticRegression(max_iter=2000, C=4.0, solver="liblinear").fit(vec.transform(dev.payload.values[idx["train"]]), dev.harmonized_label.values[idx["train"]])
        url_ref = {k: lr.predict_proba(vec.transform(f.payload.values))[:, 1] for k, (_, _, f) in eval_sets.items()}
        r["auc"] = {k: MT.classification(f.harmonized_label.values, url_ref[k]).get("roc_auc") for k, (_, _, f) in eval_sets.items()}
    ALPHA, ALPHA_FP, DELTA, GAMMA = 0.01, 0.02, 0.1, 0.01
    rows, preds = [], {k: {"full": [], "visual": []} for k in eval_sets}
    vis_only = np.array([1, 0, 0, 1], np.float32)
    per, summary = pd.DataFrame(), None
    from .invariant import CIPHERNet
    data_fp = _fingerprint("1.5", prof.large_epochs, st.hw["batch"], prof.large_pair_fraction,
                           dev.payload_sha256.astype(str).values[idx["train"]].tolist()[:: max(1, len(idx["train"]) // 5000)],
                           len(idx["train"]), int(dev.harmonized_label.values[idx["train"]].sum()))
    build = lambda: CIPHERNet(meta_dim=data["train"]["meta"].shape[1], rel_dim=data["train"]["rel"].shape[1],
                              ctx_dim=data["train"]["ctx"].shape[1], use_quality_sep=True)
    try:
        same_split = {k: v.get("sha256") for k, v in (prev_e30.get("frozen") or {}).items()} == {k: v["sha256"] for k, v in frozen.items()}
    except Exception:
        same_split = False
    legacy_ok = bool(same_split and prev_e33.get("config_hash") == st.reg.config_hash and prev_e33.get("profile", prof.name) == prof.name)
    with st.reg.run("E33_large_multiseed", resume=False) as r:
        for seed in seeds:
            t0 = time.perf_counter()
            net, hist, reused = _train_or_load(
                root / "05_MODELS" / "large" / f"CIPHERNet_large_seed{seed}.pt", _fingerprint(data_fp, "E33", seed), build,
                lambda: train_ciml(data["train"], data["validation"], cf_pairs=pairs, lam_inv=1.0, lam_con=0.1, lam_rel=0.0,
                                   modality_dropout=0.3, epochs=prof.large_epochs, bs=st.hw["batch"], device=st.cfg.device, seed=seed),
                st.cfg.device, legacy_ok=legacy_ok)
            pd.DataFrame(hist).to_csv(R / f"history_seed{seed}.csv", index=False)
            y_cal, y_val = data["calibration"]["y"], data["validation"]["y"]
            st_obj = {}
            for ev, mo in (("full", None), ("visual", vis_only)):
                pc_ = predict_ciml(net, data["calibration"], st.cfg.device, mask_override=mo)
                pv_ = predict_ciml(net, data["validation"], st.cfg.device, mask_override=mo)
                st_obj[ev] = {"p_cal": pc_, "p_val": pv_, "thr": MT.threshold_at_fpr(y_val, pv_, 0.01), "ts": SEL.TemperatureScaler().fit(pc_, y_cal),
                              "sel": SEL.select_calibrator(pc_, y_cal, seed=seed, groups=dev.group_id.values[idx["calibration"]]),
                              "crc": SEL.SelectiveEngine("crc", ALPHA, ALPHA_FP, calibrator="temperature").fit(pc_, y_cal),
                              "ltt": SEL.SelectiveEngine("ltt", ALPHA, ALPHA_FP, calibrator="temperature", delta=DELTA).fit(pc_, y_cal)}
            emb_cal = gate_features(net, data["calibration"]["img"], st.cfg.device)
            ref_groups = np.r_[dev.group_id.values[idx["calibration"]], dev.group_id.values[idx["validation"]]]
            gate = SEL.ShiftGate(GAMMA).fit(emb_cal, emb_ref=gate_features(net, data["validation"]["img"], st.cfg.device))
            for k, (role, d, f) in eval_sets.items():
                y = d["y"].astype(int)
                emb = gate_features(net, d["img"], st.cfg.device)
                gate_p = gate.pvalue(emb)
                for ev, mo in (("full", None), ("visual", vis_only)):
                    o = st_obj[ev]
                    p = predict_ciml(net, d, st.cfg.device, mask_override=mo)
                    preds[k][ev].append(p)
                    c = MT.classification(y, p)
                    m_ = d["mask"] * (mo if mo is not None else 1)
                    dec = {"crc": o["crc"].decide(p, m_), "ltt": o["ltt"].decide(p, m_)}
                    alarm = SEL.score_shift_alarm(p, np.r_[o["p_cal"], o["p_val"]], window=200, gamma=GAMMA, groups_ref=ref_groups)
                    dec["crc_gate"] = gate.apply(dec["crc"], emb)
                    dec["crc_gate"][alarm] = "ABSTAIN"
                    dec["ltt_gate"] = gate.apply(dec["ltt"], emb)
                    dec["ltt_gate"][alarm] = "ABSTAIN"
                    if ev == "visual":
                        dec["crc_shared"] = st_obj["full"]["crc"].decide(p, m_)
                    S = {kk: MT.selective_decisions(y, vv) for kk, vv in dec.items()}
                    fx = MT.recall_at_fixed_fpr(y, p, o["thr"])
                    row = {"seed": seed, "test_set": k, "role": role, "evidence": ev, "n": len(y), "auc": c.get("roc_auc"), "pr_auc": c.get("pr_auc"),
                           "f1": c["f1"], "mcc": c["mcc"], "brier": c["brier"], "ece_raw": c["ece"], "ece_temperature": MT.ece(y, o["ts"].transform(p)),
                           "ece_selected": MT.ece(y, o["sel"][1].transform(p)), "calibrator_selected": o["sel"][0],
                           "temperature": o["ts"].T, "recall_at_1pct_fpr_val_thr": fx["recall_test"], "achieved_fpr": fx["achieved_fpr_test"],
                           "gate_rate": float((gate_p < GAMMA).mean()), "alarm_rate": float(alarm.mean()),
                           "coverage_crc1": S["crc"]["coverage"], "fn_among_allowed_crc1": S["crc"]["fn_among_allowed"],
                           "selective_risk_crc1": S["crc"]["selective_risk"], "train_s": round(time.perf_counter() - t0, 1)}
                    for kk, sv in S.items():
                        for mm_ in ("coverage", "missed_phish_per_scan", "false_block_per_scan", "fn_among_allowed", "selective_risk", "n_allow"):
                            row[f"{kk}_{mm_}"] = sv[mm_]
                    rows.append(row)
            print(f"seed {seed}: " + ", ".join(f"{x['test_set']}/{x['evidence']} AUC={x['auc']:.3f}" for x in rows[-2 * len(eval_sets):]), flush=True)
        per = pd.DataFrame(rows)
        per.to_csv(R / "per_seed.csv", index=False)
        from scipy import stats as sps

        from .stats import grouped_bootstrap_ci
        summ = []
        for (k, ev), g in per.groupby(["test_set", "evidence"], sort=False):
            role, d, f = eval_sets[k]
            y = d["y"].astype(int)
            n_s = len(g)
            tq = sps.t.ppf(0.975, n_s - 1) if n_s > 1 else np.nan
            ens = np.mean(preds[k][ev], 0)
            grp = f["domain_key"].values if "domain_key" in f else (f["registrable_domain"].fillna("").values if "registrable_domain" in f else np.arange(len(y)))
            ci = grouped_bootstrap_ci(lambda a, b: MT.classification(a, b)["roc_auc"], y, ens, grp, n_iter=min(prof.bootstrap_iters, 500))
            row = {"test_set": k, "role": role, "evidence": ev, "n": len(y), "n_seeds": n_s}
            for m in ("auc", "pr_auc", "f1", "mcc", "brier", "ece_raw", "ece_temperature", "ece_selected", "recall_at_1pct_fpr_val_thr", "achieved_fpr",
                      "coverage_crc1", "fn_among_allowed_crc1", "gate_rate", "alarm_rate") + tuple(c_ for c_ in g.columns if c_.startswith(("crc_", "ltt_"))):
                row[f"{m}_mean"] = g[m].mean()
                row[f"{m}_sd"] = g[m].std(ddof=1) if n_s > 1 else 0.0
            row["calibrator_selected_mode"] = g["calibrator_selected"].mode().iloc[0] if "calibrator_selected" in g else ""
            row["calibrator_selected_counts"] = ";".join(f"{a}:{b}" for a, b in g["calibrator_selected"].value_counts().items()) \
                if "calibrator_selected" in g else ""
            row["ltt_cond_valid_share"] = cond_share(g["ltt_fn_among_allowed"], ALPHA)
            row["crc_cond_violation_share"] = 1 - cond_share(g["crc_fn_among_allowed"], ALPHA)
            row["auc_seed_ci_lo"] = row["auc_mean"] - tq * row["auc_sd"] / np.sqrt(n_s) if n_s > 1 else np.nan
            row["auc_seed_ci_hi"] = row["auc_mean"] + tq * row["auc_sd"] / np.sqrt(n_s) if n_s > 1 else np.nan
            row.update({"ensemble_auc": ci["point"], "ensemble_auc_lo": ci["lo"], "ensemble_auc_hi": ci["hi"],
                        "ensemble_ece": MT.ece(y, ens), "url_only_auc": MT.classification(y, url_ref[k]).get("roc_auc") if ev == "full" else np.nan})
            summ.append(row)
        summary = pd.DataFrame(summ)
        summary.to_csv(R / "summary.csv", index=False)
        summary[["test_set", "role", "evidence", "ece_raw_mean", "ece_raw_sd", "ece_temperature_mean", "ece_temperature_sd", "ece_selected_mean",
                 "ece_selected_sd", "calibrator_selected_counts", "brier_mean"]].to_csv(
            R / "calibration_shift.csv", index=False)
        save_json({"plan": plan, "seeds": seeds, "harness": plan["harness"], "profile": prof.name, "device": st.cfg.device, "hw": st.hw,
                   "n_dev": len(dev), "splits": dev.assigned_split.value_counts().to_dict(),
                   "sets": {k: {"role": v[0], "n": len(v[1]["y"])} for k, v in eval_sets.items()},
                   "note": "harness mode = no large corpus reachable; numbers test the code path, not the science" if plan["harness"] else ""},
                  R / "corpus_manifest.json")
        try:
            (root / "07_RESULTS" / "arrays").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(root / "07_RESULTS" / "arrays" / "large_scale.npz",
                                **{f"ens_{k.replace(':', '_')}_{ev}": np.mean(v[ev], 0) for k, v in preds.items() for ev in v},
                                **{f"y_{k.replace(':', '_')}": eval_sets[k][1]["y"] for k in eval_sets})
        except Exception as e:
            print(f"[warn] large_scale.npz not written: {type(e).__name__}: {e}")
        st.results["large_scale"] = summary
        r.update({"n_seeds": len(seeds), "harness": plan["harness"]})
    n14_seeds = seeds[: max(1, min(3, len(seeds)))]
    with st.reg.run("E34_N14_version_padding", resume=False) as r:
        Dp = ddict(dev, pad_mm, pad_ok)
        data_p = {s_: sub(Dp, idx[s_]) for s_ in leakage.SPLITS}
        sets_p = {"internal_test": data_p["test_internal"], "D03:real_generator_qr": eval_sets["D03:real_generator_qr"][1]}
        prow = []
        for seed in n14_seeds:
            net, _, _ = _train_or_load(
                root / "05_MODELS" / "large" / f"CIPHERNet_large_padded_seed{seed}.pt", _fingerprint(data_fp, "E34", seed, pad_v), build,
                lambda: train_ciml(data_p["train"], data_p["validation"], cf_pairs=None, lam_inv=0.0, lam_con=0.1, lam_rel=0.0,
                                   modality_dropout=0.3, epochs=prof.large_epochs, bs=st.hw["batch"], device=st.cfg.device, seed=seed),
                st.cfg.device)
            for k, d in sets_p.items():
                for ev, mo in (("full", None), ("visual", vis_only)):
                    pp = predict_ciml(net, d, st.cfg.device, mask_override=mo)
                    base = per[(per.seed == seed) & (per.test_set == k) & (per.evidence == ev)].auc
                    prow.append({"seed": seed, "test_set": k, "evidence": ev, "auc_padded": MT.classification(d["y"].astype(int), pp).get("roc_auc"),
                                 "auc_minimal_version": float(base.iloc[0]) if len(base) else np.nan})
        pad_df = pd.DataFrame(prow)
        pad_df.to_csv(R / "n14_version_padding.csv", index=False)
        r["mean_auc"] = pad_df.groupby(["test_set", "evidence"])[["auc_padded", "auc_minimal_version"]].mean().round(4).reset_index().to_dict("records")
        print(pad_df.groupby(["test_set", "evidence"])[["auc_padded", "auc_minimal_version"]].mean().round(4).to_string())
    with st.reg.run("E35_novel_logic_tests", resume=False) as r:
        if summary is None or per.empty or "pad_df" not in locals():
            r["status"] = "BLOCKED"
            r["reason"] = "E33 (multi-seed training/evaluation) or E34 did not complete — see 13_LOGS"
            print("E35 skipped:", r["reason"])
            return st
        it, ex = per[per.test_set == "internal_test"], per[per.test_set != "internal_test"]
        rend = json.loads((R / "n14_version_padding_render.json").read_text(encoding="utf-8"))
        pm = pad_df.groupby(["test_set", "evidence"])[["auc_padded", "auc_minimal_version"]].mean()
        g_ = lambda t, e, c: float(pm.loc[(t, e), c]) if (t, e) in pm.index else np.nan
        nl = {"alpha": ALPHA, "delta": DELTA, "gamma": GAMMA, "harness": plan["harness"], "n_seeds": len(seeds),
              "N11_ltt_cond_valid_share": cond_share(it.ltt_fn_among_allowed, ALPHA),
              "N11_crc_cond_valid_share": cond_share(it.crc_fn_among_allowed, ALPHA),
              "N11_ltt_seeds_with_allow": int((it.ltt_n_allow > 0).sum()), "N11_crc_seeds_with_allow": int((it.crc_n_allow > 0).sum()),
              "N11_ltt_allow_rate": float((it.ltt_n_allow / it.n).mean()), "N11_crc_allow_rate": float((it.crc_n_allow / it.n).mean()),
              "N11_crc_per_scan_mean": float(it.crc_missed_phish_per_scan.mean()),
              "N12_visual_state_missed_per_scan": float(it[it.evidence == "visual"].crc_missed_phish_per_scan.mean()),
              "N12_visual_shared_missed_per_scan": float(it[it.evidence == "visual"].crc_shared_missed_phish_per_scan.mean()),
              "N12_visual_state_false_block_per_scan": float(it[it.evidence == "visual"].crc_false_block_per_scan.mean()),
              "N12_visual_shared_false_block_per_scan": float(it[it.evidence == "visual"].crc_shared_false_block_per_scan.mean()),
              "N13_gate_rate_internal": float(it.gate_rate.mean()), "N13_gate_rate_shifted": float(ex.gate_rate.mean()) if len(ex) else np.nan,
              "N13_alarm_rate_internal": float(it.alarm_rate.mean()), "N13_alarm_rate_shifted": float(ex.alarm_rate.mean()) if len(ex) else np.nan,
              "N13_abstain_added_internal": float((it.crc_coverage - it.crc_gate_coverage).mean()),
              "N13_shifted_cost_ungated": float((10 * ex.crc_missed_phish_per_scan + ex.crc_false_block_per_scan + 0.3 * (1 - ex.crc_coverage)).mean()) if len(ex) else np.nan,
              "N13_shifted_cost_gated": float((10 * ex.crc_gate_missed_phish_per_scan + ex.crc_gate_false_block_per_scan + 0.3 * (1 - ex.crc_gate_coverage)).mean()) if len(ex) else np.nan,
              "N13_shifted_coverage_ungated": float(ex.crc_coverage.mean()) if len(ex) else np.nan,
              "N13_shifted_coverage_gated": float(ex.crc_gate_coverage.mean()) if len(ex) else np.nan,
              "N13_shifted_missed_per_scan_ungated": float(ex.crc_missed_phish_per_scan.mean()) if len(ex) else np.nan,
              "N13_shifted_missed_per_scan_gated": float(ex.crc_gate_missed_phish_per_scan.mean()) if len(ex) else np.nan,
              "N13_shifted_false_block_ungated": float(ex.crc_false_block_per_scan.mean()) if len(ex) else np.nan,
              "N13_shifted_false_block_gated": float(ex.crc_gate_false_block_per_scan.mean()) if len(ex) else np.nan,
              "N14_corr_minimal": rend["version_by_label_corr"], "N14_corr_padded": rend["version_by_label_corr_padded"],
              "N14_pad_version": rend["pad_version"],
              "N14_internal_full_auc_padded": g_("internal_test", "full", "auc_padded"), "N14_internal_full_auc_minimal": g_("internal_test", "full", "auc_minimal_version"),
              "N14_internal_visual_auc_padded": g_("internal_test", "visual", "auc_padded"), "N14_internal_visual_auc_minimal": g_("internal_test", "visual", "auc_minimal_version"),
              "N14_real_visual_auc_padded": g_("D03:real_generator_qr", "visual", "auc_padded"), "N14_real_visual_auc_minimal": g_("D03:real_generator_qr", "visual", "auc_minimal_version")}
        save_json(nl, R / "novel_logic.json")
        r.update(nl)
        print(json.dumps(nl, indent=1, default=float))
        print(summary[["test_set", "role", "evidence", "n", "n_seeds", "auc_mean", "auc_sd", "ensemble_auc", "ece_raw_mean", "ece_temperature_mean"]].round(4).to_string())
    with st.reg.run("E36_public_qr_datasets", resume=False) as r:
        if not (getattr(st, "public_qr", None) or {}):
            r["status"] = "BLOCKED"
            r["reason"] = "no public QR-image dataset (D15, D16) in this run: put Data_sets.rar or the image folders in DATA_INBOX"
            print("E36 skipped:", r["reason"])
        else:
            from . import public_qr as PQ

            def load_net(seed):
                import torch
                ck = root / "05_MODELS" / "large" / f"CIPHERNet_large_seed{seed}.pt"
                try:
                    m = json.loads(ck.with_suffix(".json").read_text(encoding="utf-8"))
                    if m.get("fp") != _fingerprint(data_fp, "E33", seed):
                        return None
                    net = build().to(st.cfg.device)
                    net.load_state_dict(torch.load(ck, map_location=st.cfg.device, weights_only=True))
                    return net.eval()
                except Exception as e:
                    print(f"  E36: seed {seed} not loaded ({type(e).__name__})")
                    return None
            ref = (lambda pl: lr.predict_proba(vec.transform(pl))[:, 1]) if ("lr" in locals() and "vec" in locals()) else \
                (lambda pl: np.full(len(pl), np.nan))
            out = PQ.run(st, dev_urls=dev_urls, dev_dom=dev_dom, ddict=ddict, vis_only=vis_only, load_net=load_net, seeds=seeds,
                         url_ref=ref, device=st.cfg.device, out_dir=root / "07_RESULTS" / "public_qr", fig_root=root,
                         dev_labels=dict(zip(dev.canonical_url_sha256, dev.harmonized_label)), n_iter=min(500, prof.bootstrap_iters))
            r.update(out)
            print(json.dumps(out, indent=1, default=float))
    return st
