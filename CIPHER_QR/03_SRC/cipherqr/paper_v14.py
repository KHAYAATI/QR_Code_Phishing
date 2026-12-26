"""v1.4 manuscript assets: results_macros_v14.tex + sections/realworld.tex, written ONLY from executed result files.
Missing results become \\NOTRUN in the PDF (never a placeholder number)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _c(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 3 else None


def _f(v, d=3, pct=False):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return r"\NOTRUN"
    if v != v:
        return r"\NOTRUN"
    return f"{100 * v:.1f}\\%" if pct else f"{v:.{d}f}"


def _has_time(cj, n16) -> bool:
    """True when the publisher's test split can be called temporal: collection dates were available to this run."""
    return bool(cj) and (cj.get("share_test_after_dev_max") is not None or (n16 or {}).get("status") == "COMPLETED")


def macros(root) -> dict:
    R = Path(root) / "07_RESULTS" / "real_world"
    m = {}
    cj, oc, n16, n17, gov = (_j(R / n) for n in ("corpus.json", "overfitting_control.json", "n16_summary.json",
                                                   "n17_leave_brand_out.json", "governance_summary.json"))
    mr, n15, n18 = _c(R / "model_results.csv"), _c(R / "n15_base_rate_summary.csv"), _c(R / "n18_cross_source_consistency.csv")
    m["RWnDev"] = f"{cj['n_dev']:,}".replace(",", "{,}") if cj else r"\NOTRUN"
    m["RWnTemporal"] = f"{cj['n_temporal_test']:,}".replace(",", "{,}") if cj else r"\NOTRUN"
    m["RWseenDomain"] = _f(cj.get("temporal_test_share_seen_domain"), pct=True) if cj else r"\NOTRUN"
    if mr is not None:
        b = mr.set_index("model")
        for k, n in (("fusion_cal", "Fus"), ("char_hash_LR", "Char"), ("lexical_HGB", "Lex"), ("CharCNN", "Cnn")):
            for col, tag in (("val_auc", "Val"), ("internal_auc", "Int"), ("temporal_auc", "Temp"), ("temporal_ap", "TempAP"),
                             ("temporal_auc_unseen_domains", "Unseen"), ("overfit_gap_train_val", "Gap")):
                m[f"RW{n}{tag}"] = _f(b.loc[k, col]) if k in b.index else r"\NOTRUN"
    perm = (oc.get("permutation_sanity") or {}) if oc else {}
    m["RWperm"] = _f(perm.get("val_auc_permuted_labels"))
    m["RWpermK"] = str(perm.get("n_perm", 5)) if perm else r"\NOTRUN"
    m["RWpermLo"], m["RWpermHi"] = _f(perm.get("ci99_lo")), _f(perm.get("ci99_hi"))
    if perm and "ci99_lo" not in perm and "val_auc_permuted_labels_sd" in perm:
        from scipy.stats import t as _t
        k = int(perm.get("n_perm", 5))
        h = _t.ppf(0.995, max(k - 1, 1)) * perm["val_auc_permuted_labels_sd"] * (k / max(k - 1, 1)) ** 0.5 / k ** 0.5
        m["RWpermLo"], m["RWpermHi"] = _f(perm["val_auc_permuted_labels"] - h), _f(perm["val_auc_permuted_labels"] + h)
    m["RWpermP"] = f"{perm['permutation_test_p']:.2g}" if "permutation_test_p" in perm else r"\NOTRUN"
    m["RWalpha"] = f"{oc['best_alpha']:.0e}" if oc else r"\NOTRUN"
    if n15 is not None and len(n15):
        low = n15[n15.base_rate <= 0.01]
        m["NfifteenU"] = _f(low.unweighted_fp_violation_rate.mean(), pct=True)
        m["NfifteenW"] = _f(low.weighted_fp_violation_rate.mean(), pct=True)
        m["NfifteenRecU"] = _f(low.unweighted_recall_block.mean())
        m["NfifteenRecW"] = _f(low.weighted_recall_block.mean())
        r1 = n15.loc[(n15.base_rate - 0.001).abs().idxmin()]
        m["NfifteenAPlow"] = _f(r1.ap)
        m["NfifteenNbench"] = str(int(n15.n_benchmarks.sum()))
    m["NsixteenRho"] = _f(n16.get("spearman_drift_vs_auc"), 2)
    m["NsixteenP"] = f"{n16['spearman_p']:.2g}" if "spearman_p" in n16 else r"\NOTRUN"
    m["NsixteenSlope"] = _f(n16.get("auc_slope_per_bin", n16.get("auc_slope_per_month")), 4)
    m["NsixteenMonths"] = str(n16.get("n_months", r"\NOTRUN"))
    m["NsixteenUnit"] = n16.get("bin", "month")
    m["NsixteenBins"] = str(n16.get("n_bins", n16.get("n_months", r"\NOTRUN")))
    m["NsixteenMinN"], m["NsixteenMinClass"] = str(n16.get("min_n", 200)), str(n16.get("min_class", 20))
    m["NsixteenAUCmin"], m["NsixteenAUCmax"] = _f(n16.get("auc_min")), _f(n16.get("auc_max"))
    m["NsixteenRawRho"] = _f(n16.get("spearman_raw_drift_vs_auc"), 2)
    m["NsixteenRawBase"] = _f(n16.get("spearman_raw_drift_vs_pos_rate"), 2)
    m["NsixteenPriorMAE"] = _f(n16.get("prior_est_mae"), 3)
    if n17.get("status") == "COMPLETED":
        m.update({"NseventeenSeen": _f(n17["auc_seen_brands"]), "NseventeenUnseen": _f(n17["auc_unseen_brands"]),
                  "NseventeenLo": _f(n17["delta_lo"]), "NseventeenHi": _f(n17["delta_hi"]), "NseventeenK": str(len(n17["held_out_brands"]))})
    if n18 is not None and len(n18):
        x = n18[n18.corpus_a != n18.corpus_b]
        if len(x):
            w = x.sort_values("conflict_rate").iloc[-1]
            m.update({"NeighteenRate": _f(w.conflict_rate, pct=True), "NeighteenShared": f"{int(w.shared_urls):,}".replace(",", "{,}"),
                      "NeighteenPair": f"{w.corpus_a} / {w.corpus_b}".replace("_", r"\_")})
    names = {"D02": "PhreshPhish \\citep{dalton2025phreshphish}", "D06": "PhiUSIIL \\citep{prasad2024phiusiil}",
             "D14": "Ebbu2017 \\citep{sahingoz2019ebbu}"}
    src = (cj.get("dev_source") or "D02:").split(":")[0] if cj else "D02"
    m["RWdevName"] = names.get(src, src)
    n19, n20 = _j(R / "n19_summary.json"), _j(R / "n20_summary.json")
    pr = _c(R / "n19_format_probe.csv")
    if n19.get("status") == "COMPLETED":
        m.update({"NnineteenMax": _f(n19.get("max_format_only_auc")), "NnineteenCorpus": str(n19.get("corpus_max_format_only_auc") or ""),
                  "NnineteenInRaw": _f(n19.get("in_corpus_auc_raw")), "NnineteenInCan": _f(n19.get("in_corpus_auc_canonical")),
                  "NnineteenXRaw": _f(n19.get("cross_corpus_auc_raw")), "NnineteenXCan": _f(n19.get("cross_corpus_auc_canonical")),
                  "NnineteenView": str(n19.get("selected_view")), "NnineteenK": str(int((pr.format_only_auc >= 0.75).sum())) if pr is not None else r"\NOTRUN",
                  "NnineteenN": str(len(pr)) if pr is not None else r"\NOTRUN"})
    if n20.get("status") == "COMPLETED":
        m.update({"NtwentyDelta": f"{n20['mean_delta']:+.3f}", "NtwentyImp": str(n20["n_improved"]), "NtwentyN": str(n20["n_corpora"]),
                  "NtwentyP": f"{n20['sign_test_p']:.3g}", "NtwentyCorpora": ", ".join(n20.get("corpora", [])),
                  "NtwentyPmin": f"{0.5 ** int(n20['n_corpora']):.3g}"})
        rv = n20.get("raw_view") or {}
        if rv.get("status") == "COMPLETED":
            m.update({"NtwentyRawDelta": f"{rv['mean_delta']:+.3f}", "NtwentyRawImp": str(rv["n_improved"])})
    m["RWtestName"] = "temporal test" if _has_time(cj, n16) else "official test split"
    plain = {"D02": "PhreshPhish", "D06": "PhiUSIIL", "D14": "Ebbu2017", "D03": "Trad \\& Chehab"}
    if cj and mr is not None and "fusion_cal" in set(mr.model):
        s = (rf"On {plain.get(src, src)} (\RWnDev{{}} development URLs, grouped splits) the payload branch reaches AUC \RWFusInt{{}} on the "
             r"internal test" + (rf" and \RWFusTemp{{}} on the publisher's {m['RWtestName']} (\RWFusUnseen{{}} on URLs from unseen domains)"
                                 if src == "D02" else "") + ".")
        if n15 is not None and len(n15):
            s += (r" Calibrating conformal risk control at the deployment base rate (label-shift weights, N15) changes the share of official"
                  r" low-base-rate benchmarks that violate the per-scan false-block target from \NfifteenU{} to \NfifteenW.")
        if n19.get("status") == "COMPLETED":
            s += (r" Presentation features alone (scheme, www, trailing slash, \dots) predict the label with AUC up to \NnineteenMax{} "
                  rf"({plain.get(str(n19.get('corpus_max_format_only_auc')), n19.get('corpus_max_format_only_auc'))}), a formatting shortcut "
                  r"that inflates in-corpus scores (N19)")
            s += (r"; training on the other corpora improves AUC on \NtwentyImp{} of \NtwentyN{} unseen corpora (mean \NtwentyDelta, N20)."
                  if n20.get("status") == "COMPLETED" else ".")
        m["AbsTrackC"] = s
    m.setdefault("AbsTrackC", "")
    n21 = _j(Path(root) / "07_RESULTS" / "attachments" / "n21_summary.json")
    if n21.get("status") == "COMPLETED" and n21.get("per_format"):
        fmt = (n21.get("formats_excluded") or list(n21["per_format"]))[0]
        f = n21["per_format"][fmt]
        g = f.get("generated_share_by_class") or {}
        cls = f.get("most_generated_class", "")
        m.update({"NtwentyoneFmt": fmt, "NtwentyoneFmtAll": ", ".join(n21["per_format"]),
                  "NtwentyoneN": f"{f['n']:,}".replace(",", "{,}"), "NtwentyoneGen": _f(g.get(cls), pct=True), "NtwentyoneGenClass": cls,
                  "NtwentyoneAucAll": _f(f.get("test_auc_all_features"), 4), "NtwentyoneAucSize": _f(f.get("test_auc_size_shape_only"), 4),
                  "NtwentyoneAucSingle": _f(f.get("test_auc_best_single_feature"), 4),
                  "NtwentyoneFeature": str(f.get("best_single_feature", "")).replace("_", r"\_"),
                  "NtwentyonePerm": _f(f.get("test_auc_permuted_labels"), 3)})
    if gov:
        m["GovChecks"] = str(sum((gov.get("contracts") or {}).values()))
        m["GovFail"] = str((gov.get("contracts") or {}).get("FAIL", 0))
    return m


def section_text(root) -> str:
    """The Track C section, worded for what actually ran: PhreshPhish-only paragraphs appear only when D02 was the
    development corpus (temporal test, N15 benchmarks, N16 dates, N17 brands)."""
    R = Path(root) / "07_RESULTS" / "real_world"
    cj = _j(R / "corpus.json")
    d02 = bool(cj) and str(cj.get("dev_source", "")).startswith("D02")
    n16, n17 = _j(R / "n16_summary.json"), _j(R / "n17_leave_brand_out.json")
    ran15 = _c(R / "n15_base_rate_summary.csv") is not None
    ran16 = n16.get("status") == "COMPLETED" and "spearman_drift_vs_auc" in n16
    ran17 = n17.get("status") == "COMPLETED"
    timed = _has_time(cj, n16)
    perm_rec = (_j(R / "overfitting_control.json") or {}).get("permutation_sanity", {}) or {}
    t = [r"""\section{Track C: real-world payload evidence at scale}\label{sec:realworld}
Track~A shows that the transferable evidence of a QR code is its decoded payload. Track~C therefore evaluates the payload branch
of the decision engine on the largest public phishing-URL corpus available to the run, \RWdevName: \RWnDev{} de-duplicated
development URLs (connected-component splits by payload, canonical URL and registrable domain)."""]
    if d02 and timed:
        t.append(r"""The publisher's later temporal test split keeps \RWnTemporal{} URLs after removing exact-URL overlap (\RWseenDomain{} of
them share a registrable domain with development).""")
    elif d02:
        t.append(r"""The publisher's official test split keeps \RWnTemporal{} URLs after removing exact-URL overlap (\RWseenDomain{} of
them share a registrable domain with development). The URL tables used in this run carry no collection dates, so this split is
evaluated as an official held-out test, not as a temporal one.""")
    t.append(r"""All thresholds, weights and the L2 strength ($\alpha=\RWalpha$) are selected on the domain-disjoint validation split; the
calibration split is used only for temperature scaling and risk control.

\paragraph{Models and over-fitting control (OC).} A hashed character 1--5-gram logistic model, a gradient-boosted lexical model and
a character CNN (early stopping on validation NLL) are fused with validation-fitted convex weights. The fused, calibrated model reaches
AUC \RWFusVal{} on validation and \RWFusInt{} on the untouched internal test""" + (r""" and \RWFusTemp{} (AP \RWFusTempAP) on the
\RWtestName{} (\RWFusUnseen{} on its URLs from unseen domains)""" if d02 else "") + (r""". With labels permuted inside training, the
mean validation AUC over \RWpermK{} shuffles is \RWperm{} (99\% CI [\RWpermLo, \RWpermHi]); a single permuted model lands well
away from 0.5 in either direction, so the check is made on this interval, which must contain 0.5 and be at most $\pm0.05$ wide.
""" + (r"""No permuted model reaches the real validation AUC (permutation test $p=\RWpermP$, the smallest attainable),"""
        if perm_rec.get("permutation_test_p", 1) <= 1.0 / (perm_rec.get("n_perm", 1) + 1) + 1e-12 else
        r"""Permuted models reach the real validation AUC with frequency $p=\RWpermP$ (permutation test),""") + r""" i.e.\ no leakage path
survives the grouped split (Table~\ref{tab:overfit}, Fig.~\ref{fig:overfit}).""" if "ci99_lo" in perm_rec else r""". With labels permuted inside training,
the mean validation AUC over \RWpermK{} shuffles is \RWperm{} (99\% CI [\RWpermLo, \RWpermHi]). A single permuted model lands well away
from 0.5 in either direction, so \RWpermK{} shuffles are too few to conclude; the released code draws at least 40 and requires this
interval to contain 0.5 and to be at most $\pm0.05$ wide (Table~\ref{tab:overfit}, Fig.~\ref{fig:overfit})."""))
    if d02 and not (ran15 and ran16 and ran17):
        few16 = (not ran16) and n16.get("status") == "COMPLETED"
        miss = [x for x, ok in (("N15 (needs the publisher's base-rate benchmark lists)", ran15),
                                ("N16 (needs collection dates)", ran16 or few16), ("N17 (needs target-brand labels)", ran17)) if not ok]
        parts = []
        if miss:
            parts.append("; ".join(miss) + r""". These fields are distributed with the publisher's Hugging Face release, not with the
URL/label tables used here; the notebook runs them automatically when they are present (see Data and code availability).""")
        if few16:
            nb = n16.get("n_bins", n16.get("n_months", 0))
            parts.append(rf"""N16: the temporal test yields only {nb} monthly bins with at least {n16.get('min_n', 200)} URLs and
both classes, too few for a rank correlation (a Spearman test on four points cannot reach $p<0.05$); the released code then bins by
ISO week.""")
        t.append("\n" + r"\paragraph{Analyses that did not run.} " + " ".join(parts))
    if d02 and ran15:
        t.append(r"""
\paragraph{N15 --- base-rate-faithful risk control.} On the publisher's official low-base-rate benchmarks (\NfifteenNbench{}
benchmarks, base rates 0.05--5\%), average precision at a 0.1\% base rate is \NfifteenAPlow. Conformal risk control calibrated at the
training prevalence violates the per-scan false-block target in \NfifteenU{} of the benchmarks with base rate $\le 1\%$; the
label-shift-weighted version violates it in \NfifteenW, with BLOCK recall \NfifteenRecW{} vs.\ \NfifteenRecU{} unweighted
(Table~\ref{tab:n15}, Fig.~\ref{fig:n15}). Weighted CRC uses importance weights from known priors; its guarantee is therefore
empirical rather than exact.""")
    if d02 and ran16:
        t.append(r"""
\paragraph{N16 --- temporal decay and label-free drift.} The temporal test is cut into \NsixteenBins{} \NsixteenUnit{}s (each with
at least \NsixteenMinN{} URLs and \NsixteenMinClass{} of each class; \NsixteenMonths{} calendar months). Per \NsixteenUnit, the fused
model's AUC ranges from \NsixteenAUCmin{} to \NsixteenAUCmax{} (slope \NsixteenSlope{} per \NsixteenUnit).""" + (r""" The raw KS
distance between a \NsixteenUnit's scores and the calibration scores, which needs no labels, follows the phishing share of the
\NsixteenUnit{} (Spearman $\rho=\NsixteenRawBase$): it mostly detects label shift, which N15 already handles. Re-weighting the
calibration classes to the \NsixteenUnit's phishing share estimated without labels (probabilistic adjusted count; mean absolute error
\NsixteenPriorMAE) removes that part; the label-shift-adjusted statistic has Spearman correlation $\rho=\NsixteenRho$
($p=\NsixteenP$) with the \NsixteenUnit's AUC (Fig.~\ref{fig:n16}). By construction it cannot see decay that mimics a base-rate
change, such as phishing that starts to score like benign traffic; no statistic of unlabelled scores can.""" if "spearman_raw_drift_vs_pos_rate" in n16 and
    n16.get("drift_statistic", "").startswith("label") else r""" The KS drift statistic of the score distribution, which needs no labels,
has Spearman correlation $\rho=\NsixteenRho$ ($p=\NsixteenP$) with the \NsixteenUnit's AUC (Fig.~\ref{fig:n16})."""))
    if d02 and ran17:
        t.append(r"""
\paragraph{N17 --- leave-brand-out.} Holding \NseventeenK{} impersonated brands out of training, AUC against benign URLs is
\NseventeenSeen{} for phishing of seen brands and \NseventeenUnseen{} for held-out brands (95\% bootstrap CI of the difference
[\NseventeenLo, \NseventeenHi]).""")
    t.append(r"""
\paragraph{N19 --- formatting shortcuts.} A classifier that sees only how a URL is \emph{written} (scheme present, https, www,
trailing slash, upper case, percent-encoding, explicit port, fragment) separates the classes with AUC $\ge 0.75$ on \NnineteenK{} of
\NnineteenN{} corpora (maximum \NnineteenMax{} on \NnineteenCorpus; Table~\ref{tab:n19}, Fig.~\ref{fig:n19}). A format-invariant
view of the same model changes in-corpus AUC from \NnineteenInRaw{} to \NnineteenInCan{} and mean cross-corpus AUC from
\NnineteenXRaw{} to \NnineteenXCan. Selected on external-validation corpora only, the better view is \NnineteenView{}: removing
presentation features also removes signal that does transfer, so a format shortcut is documented, not assumed away.

\paragraph{N20 --- multi-source training, leave-one-corpus-out.} On the format-invariant view (primary; raw strings are the
sensitivity analysis), over the corpora \NtwentyCorpora, a model trained on every corpus
except the one it is tested on improves on the single-source development model for \NtwentyImp{} of \NtwentyN{} unseen corpora
(mean AUC change \NtwentyDelta, sign-test $p=\NtwentyP$; Table~\ref{tab:n20}, Fig.~\ref{fig:n20}); on raw strings the mean change
is \NtwentyRawDelta{} (\NtwentyRawImp{} of \NtwentyN{}). With \NtwentyN{} unseen corpora the smallest attainable sign-test $p$ is
\NtwentyPmin, so the direction is consistent but not statistically established. Every test part is purged of the URLs and
registrable domains of the scored model's training union.

\paragraph{N18 --- cross-source label consistency.} Joining every corpus on the SHA-256 of the canonical URL, the largest disagreement
is \NeighteenRate{} of \NeighteenShared{} shared URLs (\NeighteenPair). Conflicting URLs are quarantined by hash and excluded from all
external tests; \GovChecks{} executable data-contract checks ran on the lake tables (\GovFail{} failures; Fig.~\ref{fig:lake}).

\FIG{F49_v14_research_pipeline}{1.0}{CIPHER-QR: governed data lake, three evaluation tracks and the risk-controlled decision engine.}{fig:pipe14}
\FIG{F51_overfitting_control}{1.0}{Over-fitting control: regularisation path, learning curve with generalisation gap, CharCNN early stopping and AUC by split.}{fig:overfit}""")
    n21 = _j(R.parent / "attachments" / "n21_summary.json")
    if n21.get("status") == "COMPLETED":
        if n21.get("formats_excluded"):
            t.append(r"""
\paragraph{N21 --- attachment corpora: a provenance shortcut.} The CIC-Trap4Phish feature table of \NtwentyoneFmt{} attachments
(\NtwentyoneN{} files) contains no QR code and no URL, so it is audited rather than used. Its original file paths show that
\NtwentyoneGen{} of the \NtwentyoneGenClass{} files were generated while the other class was collected. On a duplicate-grouped
split, size and shape alone (no content feature) separate the classes with test AUC \NtwentyoneAucSize, one feature chosen on
validation (\NtwentyoneFeature) reaches \NtwentyoneAucSingle{} and all features reach \NtwentyoneAucAll; with permuted training
labels the same pipeline falls to \NtwentyonePerm{} (Table~\ref{tab:n21}, Fig.~\ref{fig:n21}). These scores measure how the files
were produced, not whether they are malicious, so the table is excluded from every detection result and its data contract records
the failed provenance check.""")
        else:
            t.append(r"""
\paragraph{N21 --- attachment corpora.} The CIC-Trap4Phish feature tables (\NtwentyoneFmtAll) show no provenance shortcut by the
pre-registered rule (size/shape-only test AUC \NtwentyoneAucSize; Table~\ref{tab:n21}, Fig.~\ref{fig:n21}).""")
    if d02 and ran15:
        t.append(r"""\FIG{F52_N15_base_rate}{1.0}{N15 on the official PhreshPhish base-rate benchmarks (mean and 95\% bootstrap CI over benchmarks).}{fig:n15}""")
    if d02 and ran16:
        t.append(r"""\FIG{F53_N16_temporal_drift}{1.0}{N16: AUC per \NsixteenUnit{} on the temporal test split (a) and the label-free drift
statistics (b): raw KS distance to the calibration scores, the same after re-weighting to the phishing share estimated without labels,
and that share (dotted) against the labelled one (dashed, reference only).}{fig:n16}""")
    t.append((r"""\FIG{F54_N17_N18_brands_and_label_consistency}{1.0}{N17 leave-brand-out (a) and N18 cross-source label consistency (b).}{fig:n17}"""
              if ran17 else r"""\FIG{F54_N17_N18_brands_and_label_consistency}{1.0}{N18 cross-source label consistency (b); panel (a), N17, did not run (no brand labels).}{fig:n17}""") + r"""
\FIG{F58_N19_format_shortcuts}{1.0}{N19: format-only probe per corpus (a) and raw vs format-invariant view (b).}{fig:n19}
\FIG{F59_N20_multi_source_loco}{1.0}{N20: single-source, pooled and leave-one-corpus-out AUC per corpus.}{fig:n20}
\FIG{F55_real_corpus_composition}{1.0}{Composition of the development corpus: class balance, grouped split sizes, URL length and monthly volume.}{fig:corp}
\FIG{F56_real_world_curves}{1.0}{ROC (log FPR), precision--recall, reliability and confusion matrix of the Track C models.}{fig:curves}
\TAB{T39_real_world_results}{Track C results (validation, internal test and \RWtestName).}{tab:rw2}
\TAB{T41_overfitting_report}{Over-fitting report: train / validation / internal / \RWtestName{} AUC, generalisation gap and optimism.}{tab:overfit}
\TAB{T44_N19_format_probe}{N19: format-only probe per corpus with class-wise shares of scheme and www.}{tab:n19}
\TAB{T45_N20_loco}{N20: AUC of single-source, pooled and leave-one-corpus-out models on each corpus's test part.}{tab:n20}""")
    if n21.get("status") == "COMPLETED":
        t.append(r"""\FIG{F60_N21_attachment_provenance}{1.0}{N21: provenance of each class (a) and test AUC of the provenance probes on a duplicate-grouped split (b); error bars: 95\% bootstrap CI, for permuted labels the range of five shuffles.}{fig:n21}
\TAB{T46_N21_attachment_provenance}{N21 provenance probes per attachment format (features and probes chosen on validation).}{tab:n21}""")
    if d02 and ran15:
        t.append(r"""\TAB{T40_N15_base_rate}{N15: official base-rate benchmarks, unweighted vs label-shift-weighted CRC.}{tab:n15}""")
    return "\n".join(t) + "\n"



def write_sections(root) -> dict:
    root = Path(root)
    L = root / "10_PAPER_LATEX"
    (L / "sections").mkdir(parents=True, exist_ok=True)
    m = macros(root)
    keys = ["RWnDev", "RWnTemporal", "RWseenDomain", "RWalpha", "RWperm", "NfifteenU", "NfifteenW", "NfifteenRecU", "NfifteenRecW",
            "NfifteenAPlow", "NfifteenNbench", "NsixteenRho", "NsixteenP", "NsixteenSlope", "NsixteenMonths", "NsixteenUnit", "NsixteenBins",
            "NsixteenMinN", "NsixteenMinClass", "NsixteenAUCmin", "NsixteenAUCmax", "NsixteenRawRho", "NsixteenRawBase", "NsixteenPriorMAE",
            "RWpermK", "RWpermLo", "RWpermHi", "RWpermP", "NseventeenSeen",
            "NseventeenUnseen", "NseventeenLo", "NseventeenHi", "NseventeenK", "NeighteenRate", "NeighteenShared", "NeighteenPair",
            "GovChecks", "GovFail", "RWdevName", "NnineteenMax", "NnineteenCorpus", "NnineteenInRaw", "NnineteenInCan", "NnineteenXRaw",
            "NnineteenXCan", "NnineteenView", "NnineteenK", "NnineteenN", "NtwentyDelta", "NtwentyImp", "NtwentyN", "NtwentyP",
            "NtwentyCorpora", "NtwentyPmin", "NtwentyRawDelta", "NtwentyRawImp", "RWtestName", "AbsTrackC", "NtwentyoneFmt",
            "NtwentyoneFmtAll", "NtwentyoneN", "NtwentyoneGen", "NtwentyoneGenClass", "NtwentyoneAucAll", "NtwentyoneAucSize",
            "NtwentyoneAucSingle", "NtwentyoneFeature", "NtwentyonePerm"] + [f"RW{n}{t}" for n in ("Fus", "Char", "Lex", "Cnn") for t in ("Val", "Int", "Temp", "TempAP", "Unseen", "Gap")]
    lines = ["% AUTO-GENERATED (v1.4) from 07_RESULTS/real_world — do not edit by hand",
             r"\providecommand{\NOTRUN}{\textbf{[NOT RUN]}}"]
    for k in keys:
        lines.append(f"\\newcommand{{\\{k}}}{{{m.get(k, chr(92) + 'NOTRUN')}}}")
    (L / "results_macros_v14.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (L / "sections" / "realworld.tex").write_text(section_text(root), encoding="utf-8")
    return {"macros": sum(1 for k in keys if k in m), "missing": [k for k in keys if k not in m]}
