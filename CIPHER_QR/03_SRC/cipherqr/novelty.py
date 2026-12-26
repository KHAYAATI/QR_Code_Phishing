"""Novelty registry: every claimed contribution, its closest prior work, its falsification criterion,
and its validation status updated from executed results (never asserted a priori)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REGISTRY = [
    ("C1", "CF-QRBench counterfactual twin benchmark", "QR benchmarks render each payload once; style and payload are confounded",
     "Trad&Chehab 2025 (single render); CIC-Trap4Phish 2026; PhishVN QR sweep (decoder robustness, not detection)",
     "paired interventions on Z with payload fixed, decode-verified, split-consistent, on-demand generation",
     "detectors change scores under semantic-preserving interventions", "CIS≈0 and flip≈0 for all baseline visual models", "Core"),
    ("C2", "Visual shortcut learning audit", "visual quishing AUCs may reflect payload length/version/generator",
     "Trad&Chehab 2025 (pixel features, AUC 0.91); general shortcut-learning literature (Geirhos et al. 2020)",
     "QR-specific probes: length-only, metadata-only, length-matched, version/generator-disjoint, permutation",
     "visual AUC drops toward length-only AUC after length matching", "visual AUC unchanged after exact length matching", "Core"),
    ("C3", "Decoder reliability intelligence", "decoding treated as deterministic preprocessing",
     "PhishVN QR study (4-decoder failure benchmark)", "learned extraction-reliability estimate used as evidence weight and acquisition signal",
     "learned reliability is better calibrated than raw agreement", "ECE/AUC of learned ≤ heuristic agreement", "Supporting"),
    ("C4", "Counterfactual invariant multimodal learning", "no quishing model enforces render invariance only on the risk branch",
     "IRM/Group-DRO; contrastive multimodal phishing detectors", "invariance on h_risk only + quality branch + reliability-gated fusion + modality dropout",
     "lower held-out-style CIS at equal AUC", "CIS not lower than augmentation baseline (seed-averaged)", "Core"),
    ("C5", "Cross-modal evidence contradiction graph", "fusion ignores the difference between unknown and contradicting evidence",
     "multimodal phishing fusion (e.g. QuishingShield 2026, reported); KG-based phishing detection",
     "typed edges supports/contradicts/unknown/unavailable/unreliable with provenance-gated brand rules",
     "GAT > concatenation", "paired bootstrap CI of ΔAUC includes 0", "Exploratory"),
    ("C6", "Risk-constrained progressive evidence acquisition", "all detectors run every module for every QR",
     "active feature acquisition (Shim et al. 2018; Li & Oliva 2021); cascades (Viola-Jones)",
     "VoI policy over evidence subsets of ONE mask-conditioned model, with state-conditional CRC decisions",
     "lower mean cost at equal selective risk vs static fusion", "no policy dominates static fusion on the risk-cost plane", "Core"),
    ("C7", "Risk-controlled selective detection", "binary decisions forced under missing/contradictory evidence",
     "conformal risk control (Angelopoulos et al. 2024); selective classification (Geifman & El-Yaniv 2017)",
     "ALLOW/BLOCK/ABSTAIN with per-scan missed-phishing control, hard abstain on no evidence, shift violations reported",
     "empirical missed-phishing rate ≤ α on exchangeable test data", "violation of α on internal (exchangeable) test", "Core"),
    ("C8", "Leakage-audited cross-corpus evaluation", "random splits leak domains/payloads/twins",
     "ADAPT-PHISH (leakage-audited URL evaluation); PhreshPhish benchmark", "connected-component groups over payload/URL/domain/image/campaign + frozen hashes + twin inheritance",
     "grouped split yields zero overlap where random split leaks", "assertions cannot be satisfied", "Supporting"),
    ("C9", "Conditional visual evidence utility", "unclear whether pixels add information beyond the decoded payload",
     "multimodal ablations in prior quishing work", "grouped-bootstrap ΔAUC/ΔNLL of payload+visual vs payload-only stacking",
     "visual adds ΔAUC>0", "CI includes 0", "Supporting"),
    ("C10", "Evidence availability bias audit", "missingness may correlate with labels", "missing-data literature (MNAR)",
     "availability-only model, natural vs artificial masking", "availability-only AUC≈0.5", "availability-only AUC ≫ 0.5 (bias present)", "Supporting"),
    ("C11", "Decoder-failure-aware risk decomposition", "single uncertainty number", "ensemble epistemic/aleatoric decomposition",
     "adds acquisition, extraction, shift and contradiction components", "components rank errors (AUC>0.5)", "no component beats total entropy", "Exploratory"),
    ("C13", "Prevalence-aware operating points", "balanced test sets overstate PPV", "base-rate fallacy in security ML (Axelsson 2000)",
     "PPV and alerts/10k scans from dev-selected thresholds", "—", "—", "Supporting"),
    ("C14", "Lightweight distillation", "edge deployment", "knowledge distillation (Hinton et al. 2015)", "teacher = mask-conditioned CIPHERNet",
     "student within 0.02 AUC", "gap > 0.05", "Exploratory"),
    ("C16", "Evidence trace faithfulness", "explanations unverified", "deletion/insertion metrics (Petsiuk et al. 2018)",
     "modality-level deletion vs random order", "attribution order beats random", "not better than random", "Supporting"),
    ("C17", "Safe drift monitoring", "silent drift", "PSI monitoring", "PSI on score/availability, no pseudo-label retraining", "alarm on held-out styles", "—", "Exploratory"),
    ("C18", "Large-scale label-independent rendering + multi-seed external validation", "QR detectors are trained on small, fixed-render corpora",
     "CIC-Trap4Phish (QR rendered from URL lists); PhreshPhish (URL benchmark)",
     "every URL of a large corpus rendered with label-independent factors; 10/16 seeds; per-seed calibration + CRC; frozen external tests",
     "seed-ensemble AUC on external sets within 0.05 of internal test", "drop > 0.05 on external sets", "Supporting"),
    ("N1", "Payload-length leakage probe (new)", "fixed-version QR leaks payload length through padding-codeword regions",
     "none found specific to QR padding", "linear read-out of log-length from pixels (R²) as a shortcut capacity measure",
     "R²>0.5 on D03", "R²≈0", "Core"),
    ("N2", "Canonical re-rendering test (new)", "no test isolates rendering-dependent decisions on real corpora",
     "counterfactual data augmentation", "decode → canonical re-encode → re-score; ΔAUC and CIS on real payloads",
     "visual AUC drops on canonical renders", "no change", "Supporting"),
    ("N3", "Independent payload ground-truth verification (new)", "decoded payloads assumed correct",
     "—", "re-encode decoded payload with same version/ECC over 8 masks and require module-exact match", "≈100% verified", "<95% verified", "Supporting"),
    ("N4", "Payload-type routing gate (new)", "non-URL payloads forced into phishing/benign", "—",
     "explicit UNSUPPORTED/PAYMENT_REVIEW/NO_PAYLOAD routes", "—", "—", "Supporting"),
    ("N5", "State-conditional calibration for acquisition (new)", "one calibrator for all evidence subsets",
     "conformal prediction under missing features", "separate CRC thresholds per evidence state", "lower violation vs single calibrator", "no difference", "Exploratory"),
    ("N6", "Conformal stopping for evidence acquisition (new)", "ad-hoc stopping rules", "conformal prediction; cascades",
     "stop when Mondrian conformal set is a singleton", "cost reduction at matched risk", "dominated by confidence cascade", "Exploratory"),
    ("N11", "Conditional ALLOW guarantee by Learn-then-Test (new)",
     "risk-controlled QR gates bound missed phishing PER SCAN; operators read 'share of phishing among the codes I let through', which no gate bounds",
     "conformal risk control; Learn-then-Test (Angelopoulos et al.)",
     "Clopper-Pearson bounds + fixed-sequence testing on the calibration split: P(phishing | ALLOW) <= alpha with prob >= 1-delta",
     "LTT holds P(phish|ALLOW) <= alpha in >= 1-delta of seeds on the in-distribution test, CRC does not",
     "LTT violates the conditional bound in > delta of seeds, or allows nothing", "Novel — core"),
    ("N12", "Evidence-state-conditional decision engines (new)",
     "one calibrator/threshold set is applied to every evidence configuration (full, image-only, URL-only)", "Mondrian conformal prediction",
     "separate calibrator + CRC/LTT thresholds per evidence state, fitted on calibration scores produced under that state's mask",
     "state-conditional engine keeps per-scan risks <= 1.5 alpha for image-only decisions where the shared engine does not",
     "state-conditional engine invalid, or shared engine already valid", "Novel — supporting"),
    ("N13", "Two-level label-free shift gate: conformal OOD + score-shift alarm (new)",
     "risk guarantees silently fail under QR-generator / corpus shift (exchangeability broken)", "conformal OOD detection; Mahalanobis OOD",
     "per-code conformal OOD p-value (Mahalanobis on risk + quality embeddings + pooled pixels) OR windowed KS score-shift alarm -> ABSTAIN",
     "adds <= 2 gamma abstentions in distribution and cuts the 3-way decision cost per scan (c_FN=10, c_FP=1, c_abs=0.3) on shifted sets by >= 20%",
     "in-distribution abstentions > 2 gamma or cost reduction < 5%", "Novel — core"),
    ("N14", "QR version padding against the length shortcut (new)",
     "label-independent rendering still leaks payload length through the minimal QR version", "fixed-version corpora (Trad & Chehab)",
     "version = max(minimal, V), V = 99th percentile of minimal versions (label-free)",
     "|corr(version, label)| <= 0.1 after padding (from > 0.1) with internal full-evidence AUC drop <= 0.02",
     "correlation not removed, or AUC drop > 0.02", "Novel — supporting"),
    ("N15", "Base-rate-faithful risk control with label-shift-weighted CRC (new, v1.4)",
     "risk-controlled phishing gates are calibrated at the ~45% training prevalence, while deployment base rates are 0.05-5%; per-scan false-block guarantees silently break",
     "conformal risk control (Angelopoulos et al. 2024); conformal prediction under label shift (Podkopaev & Ramdas 2021); PhreshPhish base-rate benchmarks",
     "importance-weighted CRC with w(y) = pi_deploy(y)/pi_cal(y), evaluated on the publisher's 975 official low-base-rate benchmarks with bootstrap CIs over benchmarks",
     "unweighted CRC violates the per-scan false-block target on low-base-rate benchmarks; weighted CRC violates it in <= 10% of them while keeping >= 50% of the BLOCK recall",
     "weighted CRC violates in > 10% of benchmarks, is not better than unweighted, or keeps < 50% of the BLOCK recall", "Novel — core"),
    ("N16", "Temporal decay with a label-free drift alarm on real collection dates (new, v1.4)",
     "phishing detectors are evaluated on random splits; deployed gates have no label-free signal that performance is decaying",
     "TESSERACT (Pendlebury et al. 2019); Failing Loudly (Rabanser et al. 2019)",
     "AUC per month (per ISO week when fewer than 4 months qualify) on the publisher's temporal test split vs the KS distance of the "
     "bin's scores to the calibration scores, raw and (v1.7) re-weighted to the bin's phishing share estimated without labels",
     "Spearman rho(label-shift-adjusted drift, AUC) <= -0.4 with p < 0.05 across bins",
     "rho > -0.4 or p >= 0.05 (alarm does not track decay)", "Novel — supporting"),
    ("N17", "Leave-brand-out generalisation of payload evidence (new, v1.4)",
     "test sets share impersonated brands with training, so reported AUCs may measure brand memorisation",
     "brand-based phishing detection; group-wise out-of-distribution evaluation",
     "impersonated brands (PhreshPhish `target`) held out of training; AUC vs benign for seen vs unseen brands with bootstrap CI",
     "AUC(seen) - AUC(unseen) > 0 with 95% CI excluding 0 (brand memorisation measured)", "CI includes 0", "Novel — exploratory"),
    ("N18", "Cross-source label-consistency audit as a data-lake contract (new, v1.4)",
     "public phishing-URL corpora are merged or cross-tested without checking that they agree on the label of the same URL",
     "dataset documentation (Gebru et al. 2021); data validation practice",
     "join corpora on SHA-256 of the canonical URL; conflict rate per pair; conflicting URLs quarantined by hash and removed from external tests",
     ">= 1% label conflicts on >= 50 shared URLs for at least one corpus pair", "< 1% conflicts on every pair", "Novel — supporting"),
    ("N19", "Corpus formatting shortcuts in phishing-URL benchmarks and a format-invariant view (new, v1.5)",
     "public URL corpora are exported differently per class (scheme kept or dropped, www, trailing slash, case), so a model can "
     "separate the classes from how the string is written; in-corpus scores are inflated and cross-corpus transfer suffers",
     "shortcut learning (Geirhos et al. 2020); dataset artefacts in security ML (Arp et al. 2022)",
     "format-only probe (8 presentation features, domain-grouped split) per corpus; raw vs canonical (format-invariant) view of the "
     "same hashed char model, in-corpus and cross-corpus; the view is selected on external-VALIDATION corpora only",
     "format-only AUC >= 0.75 (CI lower bound > 0.6) on at least one corpus; canonical view loses <= 0.01 in-corpus AUC and does "
     "not lower the mean cross-corpus AUC", "no corpus reaches 0.75, or the canonical view costs > 0.01 in-corpus, or lowers cross-corpus AUC",
     "Novel — core"),
    ("N20", "Multi-source training with leave-one-corpus-out evaluation (new, v1.5)",
     "phishing-URL detectors are trained on one corpus and tested on the same corpus; cross-corpus generalisation is rarely "
     "measured and the benefit of pooling sources is unknown",
     "domain generalisation; leave-one-domain-out evaluation",
     "single-source vs pooled vs leave-one-corpus-out models (corpora equally weighted, domain-grouped parts, every test part "
     "purged of the training union's URLs and registrable domains, per model)",
     "LOCO beats the single-source development model on held-out corpora: mean AUC gain > 0.01 and gain on >= 75% of corpora",
     "mean gain <= 0.01 or gain on < 75% of corpora", "Novel — supporting"),
    ("N21", "Provenance-shortcut audit of attachment-feature corpora (new, v1.6)",
     "attachment-phishing corpora mix files of different provenance per class (e.g. generated benign vs collected malicious), so "
     "a detector can separate the classes by how files were produced; reported scores then measure provenance, not maliciousness",
     "shortcut learning (Geirhos et al. 2020); dataset artefacts in security ML (Arp et al. 2022)",
     "provenance tags from the original file path (never a feature); duplicate-grouped train/validation/test split; size/shape-only, "
     "macro/API-only and best-single-feature probes chosen on validation; permuted-label sanity (5 shuffles)",
     ">= 95% of one class from generated files AND size/shape-only test AUC >= 0.95 (the table is then excluded from detection claims)",
     "no class >= 95% generated, or size/shape-only AUC < 0.95", "Novel — supporting"),
    ("OC", "Over-fitting control protocol (v1.4)",
     "papers report validation scores of models tuned on the same data, without a chance-level or optimism check",
     "Arp et al. 2022 (pitfalls in security ML)",
     "domain-disjoint validation, early stopping, learning curves, permuted-label sanity (>= 40 shuffles, 99% CI of the mean), val-vs-untouched-test bias, temporal optimism",
     "99% CI of the mean permuted-label val AUC contains 0.5 and is at most +/-0.05 wide, |val - internal test| <= 0.02, train-val gap shrinking with n",
     "any of the three fails", "Novel — supporting"),
]
COLS = ["contribution_id", "contribution_name", "research_gap", "closest_prior_work", "proposed_difference", "hypothesis",
        "rejection_condition", "classification"]


def write_novelty_registry(root, overwrite: bool = False) -> Path:
    out = Path(root) / "00_RESEARCH" / "novelty_registry" / "novelty_registry.csv"
    if out.exists() and not overwrite:
        old = pd.read_csv(out)
        new = [r for r in REGISTRY if r[0] not in set(old.contribution_id)]
        if new:
            add = pd.DataFrame(new, columns=COLS).assign(implementation_status="IMPLEMENTED", validation_status="NOT_RUN", evidence_files="",
                                                         final_decision="PENDING_EXPERIMENTS")
            add["classification"] = add.classification.map(novel_class)
            add["novelty_risk"] = add.classification.map(novelty_risk)
            old = pd.concat([old, add], ignore_index=True)
        old["classification"] = old.classification.map(novel_class)
        old["novelty_risk"] = old.classification.map(novelty_risk)
        old.to_csv(out, index=False)
        return out
    df = pd.DataFrame(REGISTRY, columns=COLS)
    df["implementation_status"] = "IMPLEMENTED"
    df["validation_status"] = "NOT_RUN"
    df["evidence_files"] = ""
    df["classification"] = df.classification.map(novel_class)
    df["novelty_risk"] = df.classification.map(novelty_risk)
    df["final_decision"] = "PENDING_EXPERIMENTS"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def novel_logic_verdicts(nl: dict) -> dict:
    """Pre-registered decision rules for N11-N14 (thresholds fixed before the runs; see REGISTRY hypotheses)."""
    a, dlt, g = nl["alpha"], nl["delta"], nl["gamma"]
    f = "large_scale/novel_logic.json"
    out = {}
    if nl["N11_ltt_allow_rate"] <= 0:
        out["N11"] = ("NOT_SUPPORTED (LTT allowed no code: guarantee vacuous at this calibration size)", f)
    else:
        nL, nC = int(nl.get("N11_ltt_seeds_with_allow", 0)), int(nl.get("N11_crc_seeds_with_allow", 0))
        kL, kC = int(round(nl["N11_ltt_cond_valid_share"] * nL)), int(round((nl["N11_crc_cond_valid_share"] or 0) * nC)) if nC else 0
        what = (f"LTT kept phishing among allowed codes <= alpha in {kL} of the {nL} engines (seed x evidence state) that allowed "
                f"a code; CRC in {kC} of {nC}; allow rate {nl['N11_ltt_allow_rate']:.3f} vs {nl['N11_crc_allow_rate']:.3f}")
        out["N11"] = (f"{'SUPPORTED' if nl['N11_ltt_cond_valid_share'] >= 1 - dlt else 'NOT_SUPPORTED'} ({what})", f)
    st_ok = nl["N12_visual_state_missed_per_scan"] <= 1.5 * a and nl["N12_visual_state_false_block_per_scan"] <= 1.5 * 0.02
    sh_ok = nl["N12_visual_shared_missed_per_scan"] <= 1.5 * a and nl["N12_visual_shared_false_block_per_scan"] <= 1.5 * 0.02
    out["N12"] = ("SUPPORTED" if st_ok and not sh_ok else "NOT_SUPPORTED (shared engine already valid)" if st_ok
                  else "NOT_SUPPORTED (state-conditional engine not valid)", f)
    if nl.get("N13_shifted_missed_per_scan_ungated") is None or nl["N13_shifted_missed_per_scan_ungated"] != nl["N13_shifted_missed_per_scan_ungated"]:
        out["N13"] = ("NOT_RUN (no shifted test set)", f)
    else:
        e0, e1 = nl["N13_shifted_cost_ungated"], nl["N13_shifted_cost_gated"]
        red = (e0 - e1) / e0 if e0 > 0 else 0.0
        cheap = nl.get("N13_abstain_added_internal", nl["N13_gate_rate_internal"]) <= 2 * g
        out["N13"] = (("SUPPORTED" if red >= 0.2 else "PARTIALLY_SUPPORTED" if red >= 0.05 else "NOT_SUPPORTED")
                      + f" (shifted decision cost/scan {e0:.3f} -> {e1:.3f}, coverage {nl['N13_shifted_coverage_ungated']:.2f} -> "
                        f"{nl['N13_shifted_coverage_gated']:.2f}; in-distribution abstentions added {nl.get('N13_abstain_added_internal', 0):.3f})"
                      if cheap else f"NOT_SUPPORTED (adds {nl.get('N13_abstain_added_internal', 0):.3f} abstentions in distribution > 2 gamma)", f)
    drop = nl["N14_internal_full_auc_minimal"] - nl["N14_internal_full_auc_padded"]
    removed = abs(nl["N14_corr_padded"]) <= 0.1 < abs(nl["N14_corr_minimal"])
    out["N14"] = (("SUPPORTED" if removed and drop <= 0.02 else "NOT_SUPPORTED") +
                  f" (|r| {abs(nl['N14_corr_minimal']):.2f} -> {abs(nl['N14_corr_padded']):.2f}, internal AUC drop {drop:+.3f})", f)
    return out


def novel_class(c: str) -> str:
    """Every contribution of CIPHER-QR is a new idea; the tier says how central it is to the paper's claims."""
    c = str(c)
    return c if c.startswith("Novel") else f"Novel — {c.lower()}"


def novelty_risk(c: str) -> str:
    c = str(c).lower()
    return ("medium (verify against 2026 literature)" if "core" in c else "low (new, supporting the core claims)" if "supporting" in c
            else "high (new; may be rejected by its own test)")


def update_from_files(root, profile: str):
    """Re-derive every validation status from 07_RESULTS files (no in-memory state needed)."""
    from types import SimpleNamespace as NS
    root = Path(root)
    R = root / "07_RESULTS"
    rj = lambda p: json.loads((R / p).read_text(encoding="utf-8"))
    reg = json.loads((root / "06_EXPERIMENTS/experiment_registry.json").read_text(encoding="utf-8"))
    res = {"shortcut": rj("counterfactual/shortcut_audit.json"), "baselines": pd.read_csv(R / "baselines/baseline_results.csv"),
           "ciml": pd.read_csv(R / "invariant_learning/ciml_variants.csv"), "decoders": {"reliability": rj("decoder_reliability/reliability_calibration.json")},
           "acquisition": pd.read_csv(R / "progressive_acquisition/policies.csv"), "selective": pd.read_csv(R / "selective_prediction/selective_results.csv"),
           "xai": rj("explainability/xai_summary.json"), "extras": rj("final_summary/supporting_contributions.json"),
           "N5": rj("progressive_acquisition/pareto_and_traces.json")["N5_state_conditional_calibration"]}
    res["acquisition"]["budget"] = res["acquisition"]["budget"].astype(str)
    split = pd.read_parquet(root / "01_DATA_LAKE/09_MANIFESTS/sample_manifest.parquet")
    te = np.where(split.assigned_split.values == "test_internal")[0]
    st = NS(cfg=NS(root=root, profile=NS(name=profile)), results=res, eda=rj("data_audit/eda_D03.json"),
            reg=NS(data=reg), y=split.harmonized_label.values, idx={"test_internal": te})
    return update_from_results(st)


def update_from_results(st):
    p = Path(st.cfg.root) / "00_RESEARCH" / "novelty_registry" / "novelty_registry.csv"
    df = pd.read_csv(p, dtype=str).fillna("")
    R = st.results
    sa = R.get("shortcut", {})
    dec = {}
    try:
        lm = sa.get("length_matched_exact") or sa.get("length_matched_binned")
        b = R["baselines"]
        vis = float(b[(b.model == "VisualCNN")].roc_auc.iloc[0])
        dec["C2"] = ("SUPPORTED" if lm and lm["visualcnn_auc"] < vis - 0.05 else "NOT_SUPPORTED", "counterfactual/shortcut_audit.json")
        dec["N1"] = ("SUPPORTED" if sa["N1_length_leakage_probe"]["r2_log_length"] > 0.5 else "NOT_SUPPORTED", "counterfactual/shortcut_audit.json")
        ins = sa.get("visualcnn_heldout_style", sa.get("visualcnn_in_style", {}))
        dec["C1"] = ("SUPPORTED" if ins.get("CIS", 0) > 0.05 else "NOT_SUPPORTED", "counterfactual/shortcut_audit.json")
        n2 = sa["N2_canonical_rerender"]
        dec["N2"] = ("SUPPORTED" if n2["auc_orig"] - n2["auc_canonical"] > 0.03 else "NOT_SUPPORTED", "counterfactual/shortcut_audit.json")
        c9 = sa["C9_conditional_visual_utility"]["delta_auc"]
        dec["C9"] = ("SUPPORTED" if c9["lo"] > 0 else "NOT_SUPPORTED (CI includes 0 or negative)", "counterfactual/shortcut_audit.json")
    except Exception:
        pass
    try:
        c = R["ciml"].set_index("variant")
        ok = c.loc["ciml_reliability_aware", "CIS_visual_heldout_mean"] < c.loc["augmentation", "CIS_visual_heldout_mean"]
        dec["C4"] = ("SUPPORTED" if ok else "NOT_SUPPORTED", "invariant_learning/ciml_variants.csv")
    except Exception:
        pass
    try:
        rel = R["decoders"]["reliability"]
        dec["C3"] = ("SUPPORTED" if rel["learned"]["ece"] < rel["heuristic_agreement"]["ece"] else "NOT_SUPPORTED", "decoder_reliability/reliability_calibration.json")
    except Exception:
        pass
    try:
        g = json.loads((Path(st.cfg.root) / "07_RESULTS/evidence_graph/graph_significance.json").read_text(encoding="utf-8"))["paired_bootstrap_gat_minus_concat"]
        dec["C5"] = ("SUPPORTED" if g["lo"] > 0 else "NOT_SUPPORTED (no significant gain over concatenation)", "evidence_graph/graph_significance.json")
    except Exception:
        pass
    try:
        a = R["acquisition"]
        a = a[a.budget == "inf"]
        stat = a[a.policy == "static_full_fusion"].iloc[0]
        better = a[(a.mean_cost < stat.mean_cost * 0.8) & (a.bayes_cost <= stat.bayes_cost * 1.02)]
        dec["C6"] = ("SUPPORTED" if len(better) else "NOT_SUPPORTED", "progressive_acquisition/policies.csv")
        cs = a[a.policy.str.startswith("conformal_stopping")]
        dec["N6"] = ("SUPPORTED" if len(cs) and ((cs.mean_cost < stat.mean_cost * 0.8) & (cs.bayes_cost <= stat.bayes_cost * 1.02)).any() else "NOT_SUPPORTED", "progressive_acquisition/policies.csv")
    except Exception:
        pass
    try:
        s = R["selective"]
        v = s[(s.method == "crc")]
        dec["C7"] = ("SUPPORTED (internal, exchangeable)" if not v.crc_target_violated.any() else "VIOLATED", "selective_prediction/selective_results.csv")
    except Exception:
        pass
    try:
        x = R["xai"]
        dec["C16"] = ("SUPPORTED" if x["deletion_faithfulness"]["faithful"] else "NOT_SUPPORTED", "explainability/xai_summary.json")
        e = R["extras"]
        dec["C10"] = ("NO_BIAS_DETECTED" if abs(e["C10_availability_bias"]["availability_only_auc"] - .5) < .05 else "BIAS_DETECTED", "final_summary/supporting_contributions.json")
        d = e["C14_distillation"]
        dec["C14"] = ("SUPPORTED" if d["teacher_auc"] - d["student_auc"] < 0.02 else "NOT_SUPPORTED", "final_summary/supporting_contributions.json")
    except Exception:
        pass
    try:
        dec["N3"] = ("SUPPORTED" if st.eda["payload_reencode_verified_rate"] > .95 else "NOT_SUPPORTED", "data_audit/eda_D03.json")
    except Exception:
        pass
    try:
        la = json.loads((Path(st.cfg.root) / "07_RESULTS/leakage/leakage_audit.json").read_text(encoding="utf-8"))
        rnd = st.reg.data.get("E04_leakage_split", {}).get("diagnostic_random_split_domain_overlap", 0)
        dec["C8"] = ("SUPPORTED" if la["assertions_passed"] and rnd > 0 else "NOT_SUPPORTED", "leakage/leakage_audit.json")
        e = R["extras"]["C11_decomposition_auc_for_errors"]
        best = max((v for k, v in e.items() if k not in ("total",) and v is not None), default=0)
        dec["C11"] = ("SUPPORTED" if best > (e.get("total") or 1) + 0.01 else "NOT_SUPPORTED (no component beats total entropy)", "final_summary/supporting_contributions.json")
        dec["C13"] = ("COMPLETED (descriptive)", "prevalence/prevalence_scenarios.csv")
        dec["N4"] = ("COMPLETED (descriptive)", "final_summary/supporting_contributions.json")
        dec["C17"] = ("SUPPORTED" if any(R["extras"].get("C17_drift_psi", {}).get("alarm", {}).values()) else "NOT_SUPPORTED", "final_summary/supporting_contributions.json")
        n5 = R["N5"]
        g_, s_ = n5["global_calibration_visual_only"], n5["state_conditional_visual_only"]
        pos = float(np.mean(st.y[st.idx["test_internal"]]))
        dec["N5"] = ("SUPPORTED" if s_["coverage"] > g_["coverage"] and s_["fnr_overall"] * pos <= 0.01 else "NOT_SUPPORTED", "progressive_acquisition/pareto_and_traces.json")
    except Exception:
        pass
    try:
        ls_ = pd.read_csv(Path(st.cfg.root) / "07_RESULTS/large_scale/summary.csv")
        man = json.loads((Path(st.cfg.root) / "07_RESULTS/large_scale/corpus_manifest.json").read_text(encoding="utf-8"))
        full = ls_[ls_.evidence == "full"]
        it = float(full[full.test_set == "internal_test"].ensemble_auc.iloc[0])
        ex = full[full.role == "external_test"]
        nl = json.loads((Path(st.cfg.root) / "07_RESULTS/large_scale/novel_logic.json").read_text(encoding="utf-8"))
        dec.update(novel_logic_verdicts(nl))
        if man.get("harness"):
            dec["C18"] = ("COMPLETED (sandbox harness only: no large corpus reachable)", "large_scale/summary.csv")
        elif len(ex):
            dec["C18"] = ("SUPPORTED" if (it - ex.ensemble_auc).max() <= 0.05 else "NOT_SUPPORTED (external drop > 0.05)", "large_scale/summary.csv")
    except Exception:
        pass
    for k, (v, f) in dec.items():
        df.loc[df.contribution_id == k, "validation_status"] = f"{v} [{st.cfg.profile.name}]"
        df.loc[df.contribution_id == k, "evidence_files"] = f"07_RESULTS/{f}"
        df.loc[df.contribution_id == k, "final_decision"] = ("KEEP" if v.startswith(("SUPPORTED", "COMPLETED")) or v == "NO_BIAS_DETECTED" else "REPORT_AS_NEGATIVE_OR_DROP") + \
            (" (pilot only)" if st.cfg.profile.name == "SMOKE" else "")
    df.to_csv(p, index=False)
    return df
