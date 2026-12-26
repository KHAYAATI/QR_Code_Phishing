"""Publication tables T01–T31 built ONLY from 07_RESULTS / registry artifacts. Each table is exported as CSV, Parquet, XLSX
and LaTeX (booktabs). A table whose inputs are missing is written as an explicit NOT RUN stub with the reason."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _w(out, name, df, caption):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    df.to_csv(out / f"{name}.csv", index=False)
    df.to_parquet(out / f"{name}.parquet", index=False)
    try:
        df.to_excel(out / f"{name}.xlsx", index=False)
    except Exception:
        pass
    num = {c: "{:.4f}".format for c in df.select_dtypes("number").columns if df[c].dtype.kind == "f"}
    tex = df.to_latex(index=False, escape=True, formatters=num)
    (out / f"{name}.tex").write_text(f"% {caption}\n% generated from 07_RESULTS artifacts (booktabs)\n{tex}", encoding="utf-8")
    return "OK"


def _stub(out, name, reason):
    (out / f"{name}.tex").write_text(f"% NOT RUN: {reason}\n\\textbf{{[NOT RUN]}} {reason.replace('_', ' ')}\n", encoding="utf-8")
    return f"NOT_RUN: {reason}"


def make_all_tables(st) -> dict:
    root = Path(st.cfg.root)
    R = root / "07_RESULTS"
    out = root / "09_TABLES"
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    J = lambda p: json.loads((R / p).read_text(encoding="utf-8"))
    C = lambda p: pd.read_csv(R / p)

    def T(name, caption, fn):
        try:
            df = fn()
            made[name] = _w(out, name, df, caption) if df is not None and len(df) else _stub(out, name, "no rows")
        except Exception as e:
            made[name] = _stub(out, name, f"{type(e).__name__}: {str(e)[:80]}")

    T("T01_literature_comparison", "Literature comparison", lambda: pd.read_csv(root / "00_RESEARCH/literature/literature_review.csv")[
        ["key", "year", "venue", "dataset", "architecture", "reported_results", "limitations", "verification"]].head(25))
    T("T02_dataset_descriptions", "Datasets", lambda: pd.DataFrame(json.loads((root / "01_DATA_LAKE/00_REGISTRY/dataset_registry.json").read_text(encoding="utf-8"))["datasets"]).reindex(
        columns=["dataset_id", "name", "status", "license", "redistribution", "peer_review_status", "real_or_synthetic", "role"]))
    T("T03_dataset_provenance", "Provenance (downloaded files)", lambda: pd.read_parquet(root / "01_DATA_LAKE/09_MANIFESTS/download_manifest.parquet")[
        ["dataset_id", "original_filename", "file_size_bytes", "sha256", "checksum_verification_status", "download_status"]].assign(sha256=lambda d: d.sha256.str[:16] + "…"))

    def t04():
        e = J("data_audit/eda_D03.json")
        keys = ["n", "n_after_dedup", "decode_rate", "payload_reencode_verified_rate", "n_exact_dup_groups", "n_near_dup_pairs",
                "timestamps_available", "campaign_ids_available"]
        return pd.DataFrame({"property": keys, "value": [e.get(k) for k in keys]})
    T("T04_data_quality", "Data quality (D03)", t04)
    T("T05_split_statistics", "Split statistics", lambda: C("leakage/split_statistics.csv"))
    T("T06_leakage_audit", "Leakage audit", lambda: C("leakage/overlap_matrix.csv").groupby("key", as_index=False).n_overlap.sum())
    T("T07_cfqrbench_statistics", "CF-QRBench statistics", lambda: C("counterfactual/cfqrbench_stats.csv"))
    T("T08_decoder_performance", "Decoder performance", lambda: C("decoder_reliability/decoder_performance.csv"))
    T("T09_baseline_configurations", "Baseline configurations", lambda: pd.DataFrame([
        ("LogReg", "C=1, standardised"), ("MultinomialNB", "min-max scaled"), ("LinearSVM", "calibrated (3-fold)"), ("RandomForest", "300 trees, min leaf 2"),
        ("ExtraTrees", "300 trees, min leaf 2"), ("XGBoost", "400 trees, depth 6, lr 0.08"), ("LightGBM", "400 trees, 63 leaves, lr 0.05"),
        ("MLP", "(128, 64), early stopping"), ("char TF-IDF LR", "char 2–5-grams, 100k features, C=4"), ("CharCNN", "emb 32, k=3/5/7, 96 ch"),
        ("CharTransformer", "d=64, 4 heads, 2 layers"), ("VisualCNN", "4 conv blocks, width 32"), ("CIPHERNet", "6 branches, gated fusion")],
        columns=["model", "configuration"]))
    T("T10_hyperparameters", "Execution profile / hyper-parameters", lambda: pd.DataFrame(
        [(k, str(v)) for k, v in st.cfg.profile.to_dict().items()] + [(f"hw_{k}", str(v)) for k, v in getattr(st, "hw", {}).items()],
        columns=["parameter", "value"]))
    T("T11_internal_test_baselines", "Internal grouped test", lambda: C("baselines/baseline_results.csv")[
        ["features", "model", "status", "val_auc", "roc_auc", "pr_auc", "f1", "mcc", "ece"]])
    for name, rel, sub in [("T12_external_validation", "large_scale/summary.csv", "external_validation"),
                           ("T13_external_test", "large_scale/summary.csv", "external_test")]:
        T(name, name, lambda rel=rel, sub=sub: C(rel).query("role == @sub"))
    T("T14_cross_corpus_overlap", "Cross-corpus overlap removed", lambda: C("large_scale/cross_corpus_overlap.csv"))
    T("T15_temporal_evaluation", "Temporal evaluation", lambda: C("external_test/external_url_results.csv").query("subset.str.startswith('temporal')", engine="python"))
    T("T16_geographic_evaluation", "Geographic evaluation (PhishVN)", lambda: C("large_scale/summary.csv").query("test_set.str.startswith('D05')", engine="python"))

    def t17():
        sa = J("counterfactual/shortcut_audit.json")
        rows = [("length only", sa["length_only"]["auc"]), ("QR metadata only", sa["metadata_only"]["auc"]), ("mask only", sa.get("mask_only_auc")),
                ("pixels→length R² (N1)", sa["N1_length_leakage_probe"]["r2_log_length"])]
        for k in ("length_matched_binned", "length_matched_exact"):
            if sa.get(k):
                rows += [(f"{k}: VisualCNN", sa[k]["visualcnn_auc"]), (f"{k}: pixel LightGBM", sa[k]["pixel_lgbm_auc"]), (f"{k}: URL", sa[k]["url_tfidf_auc"])]
        for k in ("visualcnn_in_style", "visualcnn_heldout_style"):
            if sa.get(k):
                rows += [(f"{k}: AUC on twins", sa[k]["auc_on_twins"]), (f"{k}: CIS", sa[k]["CIS"]), (f"{k}: flip rate", sa[k]["flip_rate"])]
        n2 = sa.get("N2_canonical_rerender", {})
        rows += [("N2 canonical re-render: AUC orig", n2.get("auc_orig")), ("N2: AUC canonical", n2.get("auc_canonical"))]
        for nid in ("N7", "N8", "N9", "N10"):
            p = R / f"novelty_plugins/{nid}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                rows += [(f"{nid}: {k}", v) for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)][:5]
        return pd.DataFrame(rows, columns=["probe / test", "value"])
    T("T17_visual_shortcut_audit", "Visual shortcut audit", t17)
    T("T18_robustness", "Robustness", lambda: C("robustness/robustness.csv"))
    T("T19_missing_modality", "Missing modalities", lambda: C("missing_modalities/missing_modality_results.csv"))
    T("T20_calibration", "Calibration", lambda: C("calibration/calibrators.csv"))
    T("T21_selective_classification", "Selective classification", lambda: C("selective_prediction/selective_results.csv"))
    T("T22_acquisition_cost", "Evidence acquisition", lambda: C("progressive_acquisition/policies.csv")[
        lambda d: d.budget.astype(str) == "inf"][["policy", "coverage", "selective_risk", "bayes_cost", "mean_cost", "mean_n_actions", "auc"]])
    T("T23_ablations", "Ablations", lambda: C("ablations/ablations.csv"))

    def t24():
        s = J("statistical_tests/statistics.json")
        rows = [(k, v["diff"], v["lo"], v["hi"], v["p_bootstrap"], s["holm_adjusted_p"].get(k), s["mcnemar"][k]["p"], s["delong_independence_assumed"][k]["p"])
                for k, v in s["paired_bootstrap"].items()]
        return pd.DataFrame(rows, columns=["comparison", "ΔAUC", "CI low", "CI high", "p (bootstrap)", "p (Holm)", "p (McNemar)", "p (DeLong, indep.)"])
    T("T24_statistical_significance", "Statistical tests", t24)
    T("T25_computational_efficiency", "Latency / memory", lambda: C("computational_cost/latency_memory.csv"))
    T("T26_prevalence", "Prevalence scenarios", lambda: C("prevalence/prevalence_scenarios.csv").query("target_fpr_dev == 0.01"))

    def t27():
        b = C("baselines/baseline_results.csv")
        ours = b[(b.features == "pixel32") & (b.model == "XGBoost")]
        return pd.DataFrame([
            ("Trad & Chehab (2025), XGBoost on QR pixels", "reported in paper", "their split (not grouped)", 0.9106, "reported, not re-run"),
            ("Our re-implementation, XGBoost on 32×32 pixels", "executed", "grouped leakage-free split", float(ours.roc_auc.iloc[0]) if len(ours) else np.nan, "approximate re-implementation"),
            ("Amoah & Hayfron-Acquah (2022), LR on URLs", "reported in paper", "random split, different data", np.nan, "accuracy 96.47% (not comparable)"),
        ], columns=["method", "source", "protocol", "ROC-AUC", "note"])
    T("T27_prior_methods", "Comparison with prior methods (different protocols, not directly comparable)", t27)

    def t28():
        r = C("robustness/robustness.csv")
        rows = []
        for _, x in r.iterrows():
            cat = "clean" if x.corruption == "none" else ("extraction failure" if x.decode_success < 0.5 else
                                                           ("calibration collapse" if x.ciml_brier > 0.25 else "graceful"))
            rows.append((x.corruption, int(x.severity), round(x.decode_success, 3), round(x.ciml_auc, 3), round(x.ciml_brier, 3), cat))
        return pd.DataFrame(rows, columns=["corruption", "severity", "decode success", "AUC", "Brier", "failure category"])
    T("T28_failure_taxonomy", "Failure taxonomy", t28)
    T("T29_contribution_validation", "Contribution validation", lambda: pd.read_csv(root / "00_RESEARCH/novelty_registry/novelty_registry.csv")[
        ["contribution_id", "contribution_name", "classification", "validation_status", "final_decision"]])
    def t30():
        d = C("large_scale/summary.csv")
        pm = lambda m: d[f"{m}_mean"].map("{:.3f}".format) + " ± " + d[f"{m}_sd"].map("{:.3f}".format)
        return pd.DataFrame({"test set": d.test_set, "role": d.role.str.replace("_", " "), "evidence": d.evidence, "n": d.n, "seeds": d.n_seeds,
                             "AUC (mean ± sd)": pm("auc"), "ensemble AUC [95% CI]": d.ensemble_auc.map("{:.3f}".format) + " [" + d.ensemble_auc_lo.map("{:.3f}".format)
                             + ", " + d.ensemble_auc_hi.map("{:.3f}".format) + "]", "ECE raw": pm("ece_raw"), "ECE temp.": pm("ece_temperature"),
                             **({"ECE sel.": pm("ece_selected")} if "ece_selected_mean" in d else {}),
                             "coverage CRC 1%": pm("coverage_crc1"), "URL-only AUC": d.url_only_auc.map(lambda v: "" if v != v else f"{v:.3f}")})
    def t32():
        nl = json.loads((Path(root) / "07_RESULTS/large_scale/novel_logic.json").read_text(encoding="utf-8"))
        return pd.DataFrame([{"quantity": k, "value": v} for k, v in nl.items()])
    T("T32_novel_logic_N11_N14", "Pre-registered tests of N11-N14 (inputs of the automatic verdicts)", t32)
    T("T30_large_scale_seed_summary", "Track B: mean ± std over seeds + seed ensemble (full numbers: 07_RESULTS/large_scale/summary.csv)", t30)
    T("T31_large_scale_calibration_shift", "Track B: calibration under shift", lambda: C("large_scale/calibration_shift.csv"))
    T("T47_public_qr_datasets", "Public QR-image datasets D15/D16 (E36, supplementary): shortcut audit and transfer of the Track B detector",
      lambda: C("public_qr/summary_table.csv"))
    return made
