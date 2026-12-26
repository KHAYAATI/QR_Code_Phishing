"""v1.4 figures (F49–F58) and tables (T38–T43) for Track C, data governance and the related-work summary.
Same rules as figures.py: drawn only from executed artifacts in 07_RESULTS / 01_DATA_LAKE (diagrams are programmatic);
a figure whose inputs are missing is reported NOT_RUN, never fabricated. PDF + SVG + PNG (300 dpi), Okabe–Ito colours."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .figures import BLACK, BLUE, GREEN, GREY, ORANGE, PURPLE, RED, SKY, YELLOW, _arrow, _box, _canvas, _panel, _save, _tint, plt


def _rd(root, rel):
    p = Path(root) / rel
    if not p.exists() or p.stat().st_size < 3:
        return None
    return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else pd.read_csv(p)


def fig_v14_pipeline(root):
    """F49 — end-to-end v1.4 research pipeline: three tracks sharing one governed data lake and one decision engine."""
    fig, ax = _canvas(7.4, 4.9)
    ax.text(0.5, 0.975, "CIPHER-QR v1.4 — one governed data lake, three evaluation tracks, one risk-controlled decision engine",
            ha="center", fontsize=8.6, fontweight="bold")
    srcs = [("GitHub\nTrad & Chehab (D03)\n9,987 real QR", GREEN), ("Hugging Face\nPhreshPhish (D02)\n498k + 168k", BLUE),
            ("Hugging Face\nfed-phishing (D12)\n1.13 M URLs", BLUE), ("Hugging Face\nHannousse (D13)\n11k URLs", BLUE),
            ("UCI PhiUSIIL (D06)\n235k URLs", ORANGE), ("Zenodo PhishVN\n(D04/D05)", PURPLE), ("GitHub Ebbu2017 (D14)\n73,575 URLs", GREEN)]
    for i, (t, c) in enumerate(srcs):
        _box(ax, 0.01, 0.82 - i * 0.118, 0.15, 0.095, t, fc=_tint(c, .16), ec=c, fs=5.0)
        _arrow(ax, (0.16, 0.867 - i * 0.118), (0.205, 0.55), col=GREY, lw=0.6)
    _box(ax, 0.205, 0.17, 0.17, 0.68, "", fc=_tint(BLUE, .06), ec=BLUE, lw=1.3)
    ax.text(0.29, 0.875, "GOVERNED DATA LAKE", ha="center", fontsize=6.2, fontweight="bold", color=BLUE)
    for j, (t, c) in enumerate([("raw (immutable)\nSHA-256 · revision pin", GREY), ("bronze → silver → gold\n32-col schema · quarantine", BLUE),
                                ("data contracts\n(PASS/WARN/FAIL)", RED), ("N18 cross-source\nlabel consistency", RED),
                                ("Croissant · PROV-JSON\ndatasheets", GREEN), ("frozen grouped splits\n65/15/10/10 (C8)", ORANGE)]):
        _box(ax, 0.215, 0.755 - j * 0.1, 0.15, 0.082, t, fc="white", ec=c, fs=5.0)
    tracks = [("Track A — QR shortcut audit (D03)", "CF-QRBench twins · length / mask / version\nprobes N1–N10 · CIPHERNet (C4)", GREEN, 0.68),
              ("Track B — label-independent rendering", "PhreshPhish URLs → QR, factorial styles\nmulti-seed · N11–N14 · external sets", ORANGE, 0.45),
              ("Track C — real-world payload evidence", "temporal test · base-rate benchmarks · LOCO\nN15–N17 · N19 format · N20 multi-source · OC", BLUE, 0.22)]
    for t, sub, c, y in tracks:
        _box(ax, 0.40, y, 0.32, 0.17, "", fc=_tint(c, .12), ec=c, lw=1.2)
        ax.text(0.56, y + 0.125, t, ha="center", fontsize=5.7, fontweight="bold", color=c)
        ax.text(0.56, y + 0.05, sub, ha="center", fontsize=5.0)
        _arrow(ax, (0.375, 0.51), (0.40, y + 0.085), col=c, lw=0.9)
        _arrow(ax, (0.72, y + 0.085), (0.745, 0.53), col=c, lw=0.9)
    _box(ax, 0.745, 0.36, 0.12, 0.34, "Decision engine\n\ncalibration\n(temperature)\n\nCRC / LTT\nlabel-shift\nweights (N15)\n\nshift gate", fc=_tint(RED, .1), ec=RED, fs=5.2)
    for k, (t, c) in enumerate([("ALLOW", GREEN), ("ABSTAIN", YELLOW), ("BLOCK", RED)]):
        _box(ax, 0.885, 0.6 - k * 0.11, 0.095, 0.075, t, fc=_tint(c, .3), ec=c, fs=5.8, bold=True)
        _arrow(ax, (0.865, 0.53), (0.885, 0.637 - k * 0.11), col=c, lw=0.8)
    _box(ax, 0.745, 0.04, 0.235, 0.21, "Paper assets (executed files only)\nfigures F01–F59 · tables T01–T45\nLaTeX · BibTeX · novelty verdicts\nrelease zip + SHA-256",
         fc=_tint(PURPLE, .1), ec=PURPLE, fs=5.0)
    _arrow(ax, (0.80, 0.36), (0.83, 0.25), col=PURPLE)
    _box(ax, 0.40, 0.03, 0.32, 0.14, "Over-fitting control\ndomain-disjoint validation · early stopping\nlearning curves · permuted-label sanity\nseeds · grouped bootstrap",
         fc=_tint(GREY, .12), ec=GREY, fs=5.0)
    return _save(fig, root, "F49_v14_research_pipeline")


def fig_governance(root):
    """F50 — data-governance loop: contracts gate every layer; N18 conflicts are quarantined by hash; metadata exported."""
    fig, ax = _canvas(7.2, 3.3)
    layers = [("RAW\nimmutable", GREY), ("BRONZE\nparsed", ORANGE), ("SILVER\nharmonised", SKY), ("GOLD\ndedup · grouped", BLUE),
              ("SPLITS\nfrozen hashes", GREEN), ("EXTERNAL\nzero-shot sets", PURPLE)]
    for i, (t, c) in enumerate(layers):
        x = 0.02 + i * 0.163
        _box(ax, x, 0.55, 0.13, 0.2, t, fc=_tint(c, .18), ec=c, fs=5.6, bold=True)
        _box(ax, x + 0.01, 0.30, 0.11, 0.13, "contract\nPASS / WARN\n/ FAIL", fc="white", ec=RED, fs=5.0)
        _arrow(ax, (x + 0.065, 0.55), (x + 0.065, 0.43), col=RED, lw=0.8)
        if i < len(layers) - 1:
            _arrow(ax, (x + 0.13, 0.65), (x + 0.163, 0.65), col=GREY, lw=1.0)
    ax.text(0.5, 0.88, "Executable data contracts on every layer\n(schema · domains · uniqueness · hash format · QR capacity · split disjointness · time)",
            ha="center", fontsize=6.6, fontweight="bold")
    _box(ax, 0.02, 0.03, 0.3, 0.19, "N18 cross-source label consistency\nsame canonical URL, different labels\n→ quarantined by SHA-256\n→ excluded from external tests",
         fc=_tint(RED, .1), ec=RED, fs=5.2)
    _box(ax, 0.35, 0.03, 0.3, 0.19, "Documentation\nCroissant JSON-LD per dataset\nGebru-style datasheets\nlicence · citation · label map · stats",
         fc=_tint(GREEN, .1), ec=GREEN, fs=5.2)
    _box(ax, 0.68, 0.03, 0.3, 0.19, "Lineage\nW3C PROV-JSON graph\nraw files (SHA-256) → layers → splits\n→ results; provenance.jsonl log",
         fc=_tint(BLUE, .1), ec=BLUE, fs=5.2)
    return _save(fig, root, "F50_data_governance")


def fig_overfitting(root):
    R = "07_RESULTS/real_world/"
    a, lc, h, mr = (_rd(root, R + f) for f in ("oc_alpha_selection.csv", "oc_learning_curve.csv", "oc_charcnn_history.csv", "model_results.csv"))
    if lc is None:
        return "NOT_RUN: oc_learning_curve.csv missing"
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.4))
    if a is not None:
        axs[0].semilogx(a.alpha, a.train_auc, "o-", color=RED, label="train")
        axs[0].semilogx(a.alpha, a.val_auc, "s-", color=BLUE, label="validation")
        axs[0].set(xlabel="L2 strength α", ylabel="ROC-AUC", title="Regularisation")
        axs[0].legend(frameon=False)
    x = lc.n_train.values
    axs[1].semilogx(x, lc.train_auc, "o-", color=RED, label="train")
    axs[1].semilogx(x, lc.val_auc, "s-", color=BLUE, label="validation")
    axs[1].fill_between(x, lc.val_auc, lc.train_auc, color=_tint(RED, .25))
    axs[1].set(xlabel="training URLs", title="Learning curve")
    from matplotlib.ticker import NullFormatter
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    if h is not None and len(h):
        from matplotlib.ticker import MaxNLocator
        for s, g in h.groupby("seed"):
            axs[2].plot(g.epoch + 1, g.train_loss, "o-", ms=3, color=RED, alpha=.7, lw=.9)
            axs[2].plot(g.epoch + 1, g.val_nll, "s-", ms=3, color=BLUE, alpha=.7, lw=.9)
        axs[2].plot([], [], "o-", ms=3, color=RED, label="train loss")
        axs[2].plot([], [], "s-", ms=3, color=BLUE, label="val NLL")
        axs[2].legend(frameon=False)
        ep_max = int(h.epoch.max()) + 1
        axs[2].set_xlim(0.5, ep_max + 0.5)
        if ep_max <= 10:
            axs[2].set_xticks(range(1, ep_max + 1))
        else:
            axs[2].xaxis.set_major_locator(MaxNLocator(integer=True))
        axs[2].set(xlabel="epoch", title="CharCNN loss")
    else:
        axs[2].text(.5, .5, "CharCNN not run\n(no torch)", ha="center", va="center", transform=axs[2].transAxes, fontsize=7)
        axs[2].axis("off")
    if mr is not None:
        m = mr.set_index("model")
        cols = ["train_auc", "val_auc", "internal_auc", "temporal_auc"]
        xx = np.arange(len(cols))
        for k, (nm, r) in enumerate(m[cols].iterrows()):
            axs[3].plot(xx, r.values, "o-", lw=1, label=nm, color=[BLUE, ORANGE, GREEN, RED, PURPLE, SKY][k % 6])
        axs[3].set_xticks(xx, ["train", "val", "int.", "test"], rotation=0)
        axs[3].set(title="AUC by split")
        axs[3].legend(frameon=False, fontsize=5.5)
    for i, ax in enumerate(axs):
        _panel(ax, "abcd"[i])
    fig.tight_layout()
    return _save(fig, root, "F51_overfitting_control")


def fig_n15(root):
    s = _rd(root, "07_RESULTS/real_world/n15_base_rate_summary.csv")
    if s is None:
        return "NOT_RUN: n15_base_rate_summary.csv missing"
    s = s.sort_values("base_rate")
    x = s.base_rate.values * 100
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.3))
    axs[0].errorbar(x, s.ap, yerr=[s.ap - s.ap_lo, s.ap_hi - s.ap], fmt="o-", color=BLUE, capsize=2)
    axs[0].set(xscale="log", xlabel="phishing base rate (%)", ylabel="average precision", title="Official benchmarks")
    for kind, c, mk in (("unweighted", RED, "o"), ("weighted", GREEN, "s")):
        axs[1].errorbar(x, s[f"{kind}_false_block_per_scan"] * 1e4,
                        yerr=[(s[f"{kind}_false_block_per_scan"] - s[f"{kind}_false_block_per_scan_lo"]) * 1e4,
                              (s[f"{kind}_false_block_per_scan_hi"] - s[f"{kind}_false_block_per_scan"]) * 1e4],
                        fmt=mk + "-", color=c, capsize=2, label=f"CRC {kind}")
        axs[2].plot(x, s[f"{kind}_recall_block"], mk + "-", color=c, label=f"CRC {kind}")
    axs[1].axhline(10, ls="--", color=GREY, lw=.8)
    axs[1].text(x[0], 11, "target 10 / 10k", fontsize=5.5, color=GREY)
    axs[1].set(xscale="log", xlabel="phishing base rate (%)", ylabel="false blocks / 10k scans", title="Per-scan risk (N15)")
    axs[1].legend(frameon=False)
    axs[2].set(xscale="log", xlabel="phishing base rate (%)", ylabel="BLOCK recall", title="Utility kept")
    for i, ax in enumerate(axs):
        _panel(ax, "abc"[i])
    fig.tight_layout()
    return _save(fig, root, "F52_N15_base_rate")


def fig_n16(root):
    m = _rd(root, "07_RESULTS/real_world/n16_monthly.csv")
    if m is None or not len(m):
        return "NOT_RUN: n16_monthly.csv missing"
    sp = Path(root) / "07_RESULTS/real_world/n16_summary.json"
    summ = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    unit = summ.get("bin", "month")
    x = np.arange(len(m))
    lab = (m.period_start if "period_start" in m.columns else m.month).astype(str)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    aucs = [c for c in m.columns if c.startswith("auc_")]
    for k, c in enumerate(aucs):
        axs[0].plot(x, m[c], "o-", lw=1.1, ms=3, label=c[4:], color=[BLUE, GREEN, ORANGE, PURPLE][k % 4])
    axs[0].set(ylabel=f"ROC-AUC per {unit}", title=f"Temporal test: AUC per {unit}")
    axs[0].legend(frameon=False, fontsize=6, loc="lower right")
    w = .38 if "ks_drift_adjusted" in m.columns else .6
    axs[1].bar(x - (w / 2 if w < .5 else 0), m.ks_drift, width=w, color=_tint(RED, .35), label="KS drift (raw)")
    if "ks_drift_adjusted" in m.columns:
        axs[1].bar(x + w / 2, m.ks_drift_adjusted, width=w, color=RED, label="KS drift (label-shift adjusted)")
    axs[1].plot(x, m.pos_rate, "--", color="0.35", lw=1, label="phishing share (labels, reference)")
    if "pos_rate_est_label_free" in m.columns:
        axs[1].plot(x, m.pos_rate_est_label_free, ":", color="0.1", lw=1.1, label="phishing share estimated without labels")
    axs[1].set(ylabel="statistic / share", ylim=(0, 1.05), title="Label-free drift statistics")
    axs[1].legend(frameon=False, fontsize=5.5, loc="upper left")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels(lab, rotation=60, fontsize=5.5, ha="right")
    for i, ax in enumerate(axs):
        _panel(ax, "ab"[i])
    fig.tight_layout()
    return _save(fig, root, "F53_N16_temporal_drift")


def fig_n17_n18(root):
    n17 = _rd(root, "07_RESULTS/real_world/n17_leave_brand_out.json")
    n18 = _rd(root, "07_RESULTS/real_world/n18_cross_source_consistency.csv")
    if not n17 and n18 is None:
        return "NOT_RUN: N17/N18 results missing"
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})
    if n17 and n17.get("status") == "COMPLETED":
        v = [n17["auc_seen_brands"], n17["auc_unseen_brands"]]
        axs[0].bar(["seen brands", "held-out brands"], v, color=[BLUE, ORANGE])
        for i, t in enumerate(v):
            axs[0].text(i, t + 0.005, f"{t:.3f}", ha="center", fontsize=7)
        axs[0].set(ylim=(min(v) - 0.08, 1.0), ylabel="ROC-AUC vs benign", title=f"N17 leave-brand-out (k={len(n17['held_out_brands'])})")
    else:
        axs[0].axis("off")
    if n18 is not None and len(n18):
        names = sorted(set(n18.corpus_a) | set(n18.corpus_b))
        M = np.full((len(names), len(names)), np.nan)
        for r in n18.itertuples():
            i, j = names.index(r.corpus_a), names.index(r.corpus_b)
            M[i, j] = M[j, i] = r.conflict_rate * 100
        im = axs[1].imshow(M, cmap="Reds", vmin=0)
        short = [n.replace("_projected", "") for n in names]
        axs[1].set_xticks(range(len(names)), short, rotation=45, ha="right", fontsize=6)
        axs[1].set_yticks(range(len(names)), short, fontsize=6)
        for r in n18.itertuples():
            i, j = names.index(r.corpus_a), names.index(r.corpus_b)
            if r.shared_urls:
                axs[1].text(j, i, f"{r.conflict_rate:.1%}\n{r.shared_urls:,}", ha="center", va="center", fontsize=4.8)
        plt.colorbar(im, ax=axs[1], fraction=.046, label="label conflicts (%)")
        axs[1].set_title("N18 cross-source label consistency (shared URLs)")
    for i, ax in enumerate(axs):
        _panel(ax, "ab"[i])
    fig.tight_layout()
    return _save(fig, root, "F54_N17_N18_brands_and_label_consistency")


def fig_corpora(st_real, root):
    """F55 — composition of the real corpora: class pies, URL-length histograms, monthly volume (from the harmonised frames)."""
    if not st_real:
        return "NOT_RUN: Track C state missing"
    dev, test = st_real["dev"], st_real["test"]
    fig = plt.figure(figsize=(7.4, 4.2))
    gs = fig.add_gridspec(2, 4)
    for k, (name, d) in enumerate([("dev (train/val/cal/int.)", dev), ("temporal test", test)]):
        ax = fig.add_subplot(gs[0, k])
        if not len(d):
            ax.text(.5, .5, "no temporal\ntest split", ha="center", va="center", fontsize=7)
            ax.axis("off")
            continue
        c = d.harmonized_label.value_counts().reindex([0, 1]).fillna(0)
        ax.pie(c.values, labels=[f"benign\n{int(c[0]):,}", f"phishing\n{int(c[1]):,}"], colors=[BLUE, RED], autopct="%1.0f%%",
               textprops={"fontsize": 6}, startangle=90, wedgeprops={"linewidth": .8, "edgecolor": "white"})
        ax.set_title(name, fontsize=7)
    ax = fig.add_subplot(gs[0, 2:])
    sp = dev.assigned_split.value_counts().reindex(["train", "validation", "calibration", "test_internal"])
    ax.barh(sp.index, sp.values, color=[BLUE, ORANGE, GREEN, PURPLE])
    for i, v in enumerate(sp.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=6)
    ax.set(title="Grouped split sizes (domain-disjoint)", xlabel="URLs")
    ax = fig.add_subplot(gs[1, :2])
    for lab, c in ((0, BLUE), (1, RED)):
        ln = dev.payload[dev.harmonized_label == lab].str.len()
        ax.hist(np.log10(ln.clip(1)), bins=50, alpha=.55, color=c, density=True, label=["benign", "phishing"][lab])
    ax.set(xlabel="log10 URL length", ylabel="density", title="URL length by class")
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 2:])
    for name, d, c in (("dev", dev, BLUE), ("temporal test", test, ORANGE)):
        if not len(d) or pd.to_datetime(d.collection_timestamp, errors="coerce", utc=True).notna().sum() == 0:
            continue
        t = pd.to_datetime(d.collection_timestamp, errors="coerce", utc=True).dt.tz_localize(None).dt.to_period("M")
        vc = t.value_counts().sort_index()
        if len(vc):
            ax.plot(vc.index.to_timestamp(), vc.values, "-", color=c, label=name)
    ax.set(title="Monthly volume", ylabel="URLs")
    ax.tick_params(axis="x", rotation=30, labelsize=6)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, root, "F55_real_corpus_composition")


def fig_curves(st_real, root):
    """F56 — ROC, PR, reliability and confusion matrices on the temporal test split."""
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
    if not st_real:
        return "NOT_RUN: Track C state missing"
    if st_real.get("has_temporal", True) and len(st_real["test"]):
        sc, yt, where = st_real["scores"]["test"], st_real["test"].harmonized_label.values.astype(int), "temporal test"
    else:
        m = st_real["dev"].assigned_split.values == "test_internal"
        sc = {k: v[m] for k, v in st_real["scores"]["dev"].items()}
        yt, where = st_real["dev"].harmonized_label.values[m].astype(int), "internal test"
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2))
    cols = [BLUE, ORANGE, GREEN, RED, PURPLE, SKY]
    for k, (n, p) in enumerate(sc.items()):
        if n == "fusion":
            continue
        f, t, _ = roc_curve(yt, p)
        pr, rc, _ = precision_recall_curve(yt, p)
        axs[0].plot(f, t, color=cols[k % 6], lw=1, label=n)
        axs[1].plot(rc, pr, color=cols[k % 6], lw=1)
    axs[0].set(xscale="log", xlim=(1e-4, 1), xlabel="FPR (log)", ylabel="TPR", title=f"ROC ({where})")
    axs[0].legend(frameon=False, fontsize=5)
    axs[1].set(xlabel="recall", ylabel="precision", title="Precision–recall")
    p = sc.get("fusion_cal", next(iter(sc.values())))
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    mp = [p[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    fy = [yt[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    axs[2].plot([0, 1], [0, 1], ls="--", color=GREY, lw=.8)
    axs[2].plot(mp, fy, "o-", color=BLUE)
    axs[2].set(xlabel="predicted", ylabel="observed", title="Reliability (fusion, cal.)")
    cm = confusion_matrix(yt, (p >= 0.5).astype(int), labels=[0, 1])
    axs[3].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            axs[3].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] / cm[i].sum() > .5 else BLACK)
    axs[3].set_xticks([0, 1], ["benign", "phish"])
    axs[3].set_yticks([0, 1], ["benign", "phish"])
    axs[3].set(title="Confusion @0.5", xlabel="predicted", ylabel="true")
    for i, ax in enumerate(axs):
        _panel(ax, "abcd"[i])
    fig.tight_layout()
    return _save(fig, root, "F56_real_world_curves")


def fig_n19(root):
    pr = _rd(root, "07_RESULTS/real_world/n19_format_probe.csv")
    cv = _rd(root, "07_RESULTS/real_world/n19_view_comparison.csv")
    if pr is None or not len(pr):
        return "NOT_RUN: n19_format_probe.csv missing"
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
    pr = pr.sort_values("format_only_auc")
    yy = np.arange(len(pr))
    axs[0].errorbar(pr.format_only_auc, yy, xerr=[pr.format_only_auc - pr.lo, pr.hi - pr.format_only_auc], fmt="o", color=RED, capsize=2)
    axs[0].axvline(0.5, color=GREY, lw=.8, ls="--")
    axs[0].axvline(0.75, color=RED, lw=.8, ls=":")
    axs[0].set_yticks(yy, pr.corpus)
    axs[0].set(xlim=(0.3, 1.02), xlabel="ROC-AUC from 8 format features only", title="N19 formatting shortcut per corpus")
    if cv is not None and len(cv):
        piv = cv.pivot_table(index="corpus", values="auc", columns="view")
        piv = piv.reindex(columns=[c for c in ("raw", "canonical") if c in piv.columns])
        yy2 = np.arange(len(piv))
        for i, (_, r_) in enumerate(piv.iterrows()):
            axs[1].plot(r_.values, [i] * len(r_), color=GREY, lw=1, zorder=0)
        for c, col, mk in (("raw", ORANGE, "o"), ("canonical", BLUE, "s")):
            if c in piv:
                axs[1].scatter(piv[c], yy2, color=col, marker=mk, label=c, zorder=2)
        axs[1].set_yticks(yy2, piv.index)
        axs[1].set(xlabel="ROC-AUC of the development-corpus model", title="Raw vs format-invariant view")
        axs[1].legend(frameon=False, fontsize=6)
    for i, ax in enumerate(axs):
        _panel(ax, "ab"[i])
    fig.tight_layout()
    return _save(fig, root, "F58_N19_format_shortcuts")


def fig_n21(root):
    """F60 — N21: provenance of each class (a) and test AUC of the provenance probes (b) per attachment format."""
    pr = _rd(root, "07_RESULTS/attachments/n21_provenance_shortcut_probes.csv")
    co = _rd(root, "07_RESULTS/attachments/n21_class_composition.csv")
    if pr is None or co is None or not len(pr):
        return "NOT_RUN: N21 results missing (no CIC-Trap4Phish feature table was provided)"
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1.45]})
    lab = [f"{r.format}\n{r['class']}" for _, r in co.iterrows()]
    yy = np.arange(len(co))
    axs[0].barh(yy, co.generated_share, color=RED, label="generated files")
    axs[0].barh(yy, 1 - co.generated_share, left=co.generated_share, color=BLUE, label="collected files")
    for i, v in enumerate(co.generated_share):
        axs[0].text(0.5, i, f"{100 * v:.0f}% generated", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    axs[0].set_yticks(yy, lab)
    axs[0].set(xlim=(0, 1), xlabel="share of the class", title="Class provenance")
    axs[0].legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, -0.62), ncol=2)
    h = pr[pr.model == "HGB"].copy()
    h["lab"] = h.format + " · " + h.probe.str.replace(" (chosen on validation)", "", regex=False).str.replace(" (mean of 5)", "", regex=False)
    h = h.iloc[::-1]
    y2 = np.arange(len(h))
    perm = h.probe.str.startswith("all features, permuted")
    axs[1].axvspan(0.95, 1.0, color=_tint(RED, .18), lw=0)
    axs[1].barh(y2, h.test_auc - 0.3, left=0.3, color=np.where(perm, GREY, ORANGE))
    xerr = np.vstack([(h.test_auc - h.test_auc_lo).clip(lower=0).fillna(0), (h.test_auc_hi - h.test_auc).clip(lower=0).fillna(0)])
    axs[1].errorbar(h.test_auc, y2, xerr=xerr, fmt="none", ecolor=BLACK, lw=.7, capsize=1.5)
    axs[1].axvline(0.5, color=GREY, lw=.8, ls="--")
    axs[1].text(0.975, 0, "provenance\nshortcut\nzone", ha="center", va="center", fontsize=5.5, color=RED)
    axs[1].set_yticks(y2, h.lab, fontsize=6.5)
    axs[1].set(xlim=(0.3, 1.0), xlabel="test ROC-AUC (duplicate-grouped split)", title="N21 provenance probes")
    for i, ax in enumerate(axs):
        _panel(ax, "ab"[i])
    fig.tight_layout()
    return _save(fig, root, "F60_N21_attachment_provenance")


def fig_n20(root):
    lo = _rd(root, "07_RESULTS/real_world/n20_loco.csv")
    if lo is None or not len(lo):
        return "NOT_RUN: n20_loco.csv missing"
    if "view" in lo.columns:
        lo = lo[lo.view == "canonical"]
    corp = list(dict.fromkeys(lo.test_corpus))
    single_dev = json.loads((Path(root) / "07_RESULTS/real_world/n20_summary.json").read_text(encoding="utf-8")).get("per_corpus", []) \
        if (Path(root) / "07_RESULTS/real_world/n20_summary.json").exists() else []
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    kinds = [("single (same corpus)", lambda c: lo[(lo.test_corpus == c) & (lo.model == f"single:{c}")]),
             ("pooled (all corpora)", lambda c: lo[(lo.test_corpus == c) & (lo.model == "pooled")]),
             ("leave-this-corpus-out", lambda c: lo[(lo.test_corpus == c) & (lo.model == f"loco:{c}")])]
    w = 0.26
    for j, ((lab, f), col) in enumerate(zip(kinds, (GREY, BLUE, ORANGE))):
        vals = [float(f(c).auc.iloc[0]) if len(f(c)) else np.nan for c in corp]
        axs[0].bar(np.arange(len(corp)) + (j - 1) * w, vals, w, color=col, label=lab)
    axs[0].set_xticks(np.arange(len(corp)), corp)
    axs[0].set(ylim=(0.5, 1.0), ylabel="ROC-AUC on the corpus's test part", title="N20 in- vs out-of-corpus")
    axs[0].legend(frameon=False, fontsize=5.5, loc="lower left")
    if single_dev:
        d = pd.DataFrame(single_dev)
        yy = np.arange(len(d))
        axs[1].scatter(d.single_dev_auc, yy, color=GREY, label="single-source (dev corpus)")
        axs[1].scatter(d.loco_auc, yy, color=ORANGE, marker="s", label="multi-source (corpus left out)")
        for i, r_ in d.iterrows():
            axs[1].plot([r_.single_dev_auc, r_.loco_auc], [i, i], color=GREY, lw=1, zorder=0)
        axs[1].set_yticks(yy, d.corpus)
        axs[1].set(xlabel="ROC-AUC on a corpus never trained on", title="Unseen-corpus transfer")
        axs[1].legend(frameon=False, fontsize=5.5)
    else:
        axs[1].axis("off")
    for i, ax in enumerate(axs):
        _panel(ax, "ab"[i])
    fig.tight_layout()
    return _save(fig, root, "F59_N20_multi_source_loco")


def fig_contracts(root):
    rep = _rd(root, "01_DATA_LAKE/14_CONTRACTS/contract_report.csv")
    if rep is None or not len(rep):
        return "NOT_RUN: contract_report.csv missing"
    t = rep.pivot_table(index="layer", columns="status", values="check", aggfunc="count").fillna(0)
    t = t.reindex(columns=[c for c in ("PASS", "WARN", "FAIL") if c in t.columns])
    fig, ax = plt.subplots(figsize=(7.0, 0.35 * len(t) + 0.9))
    left = np.zeros(len(t))
    for c, col in zip(t.columns, (GREEN, YELLOW, RED)):
        ax.barh(t.index, t[c], left=left, color={"PASS": GREEN, "WARN": YELLOW, "FAIL": RED}[c], label=c)
        left += t[c].values
    ax.set(xlabel="checks", title="Data-contract outcomes per lake table")
    ax.legend(frameon=False, ncol=3, fontsize=6)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    return _save(fig, root, "F57_data_contracts")


def _tex(df, caption, label, colfmt=None, fmt="{:.3f}"):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "--" if v != v else fmt.format(v))
    d = d.astype(str).apply(lambda s: s.str.replace("_", r"\_", regex=False).str.replace("%", r"\%", regex=False)
                            .str.replace("&", r"\&", regex=False))
    cols = [str(c).replace("_", r"\_").replace("%", r"\%") for c in d.columns]
    colfmt = colfmt or "l" * len(cols)
    body = " \\\\\n".join(" & ".join(r) for r in d.values.tolist())
    return (f"% {caption}\n% generated from executed artifacts\n\\begin{{tabular}}{{{colfmt}}}\n\\toprule\n" + " & ".join(cols) +
            " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}\n")


def _ensure_literature(root) -> Path:
    """v1.5: T38 is made in section 21c, before section 22 builds the literature matrix; a fresh run therefore had no
    literature_review.csv yet and T38 silently came out NOT_RUN. Build the matrix here when it is missing."""
    root = Path(root)
    p = root / "00_RESEARCH/literature/literature_review.csv"
    script = root / "00_RESEARCH/literature/build_literature.py"
    if not p.exists() and script.exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(script)], check=True, cwd=str(root), capture_output=True)
    return p


def _data_used(root) -> str:
    """What this run actually used (from the experiment registry), for the 'this work' row of T38."""
    try:
        reg = json.loads((Path(root) / "06_EXPERIMENTS/experiment_registry.json").read_text(encoding="utf-8"))
    except Exception:
        return "see Table T43"
    e02 = reg.get("E02_harmonize") or {}
    agg = {}
    for k, n in (e02.get("external_sets") or {}).items():
        agg[k.split(":")[0]] = agg.get(k.split(":")[0], 0) + int(n)
    parts = ([f"D03 {int(e02['n_raw']):,} QR codes"] if e02.get("n_raw") else []) + [f"{d} {n:,} URLs" for d, n in sorted(agg.items())]
    return "; ".join(parts) or "see Table T43"


def related_work_table(root) -> pd.DataFrame:
    """T38 — summary of the closest work, built from the curated literature matrix (00_RESEARCH/literature)."""
    lit = pd.read_csv(_ensure_literature(root))
    keys = ["vidas2013qrishing", "sharevski2022quishing", "wahsheh2021barci", "amoah2022qr", "trad2025quishing", "nejati2026trap4phish",
            "nguyenvu2026phishvnqr", "yalda2026bphishqr", "dalton2025phreshphish", "prasad2024phiusiil", "hannousse2021benchmark",
            "sahingoz2019ebbu"]
    d = lit.set_index("key").reindex([k for k in keys if k in set(lit.key)]).reset_index()
    out = pd.DataFrame({
        "Work": d.key.map(lambda k: f"\\citet{{{k}}}"),
        "Data (size)": (d.dataset.fillna("") + " (" + d.dataset_size.fillna("").astype(str) + ")").str.replace(" ()", "", regex=False),
        "Input": d.modalities.fillna(""), "Method": d.architecture.fillna(""), "Evaluation": d.evaluation_protocol.fillna(""),
        "Open gap": d.research_gap.fillna("")})
    ours = {"Work": "CIPHER-QR (this work)", "Data (size)": _data_used(root),
            "Input": "QR image, decoded payload, metadata", "Method": "shortcut audit, CIPHERNet, risk-controlled ALLOW / BLOCK / ABSTAIN",
            "Evaluation": "grouped splits, seeds, temporal, base-rate, leave-brand-out, leave-one-corpus-out, format probe", "Open gap": "paired e-mail context; photographed codes"}
    return pd.concat([out, pd.DataFrame([ours])], ignore_index=True)


def make_tables_v14(root) -> dict:
    root = Path(root)
    T = root / "09_TABLES"
    L = root / "10_PAPER_LATEX" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    L.mkdir(parents=True, exist_ok=True)
    status = {}

    def put(name, df, caption, colfmt=None, raw_tex=False):
        df.to_csv(T / f"{name}.csv", index=False)
        tex = _tex(df, caption, name, colfmt) if not raw_tex else df
        (L / f"{name}.tex").write_text(tex, encoding="utf-8")
        status[name] = "OK"

    try:
        rw = related_work_table(root)
        rw.to_csv(T / "T38_related_work_summary.csv", index=False)
        esc = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_") if not str(s).startswith("\\cite") else str(s)
        rows = " \\\\\n".join(" & ".join(esc(v) for v in r) for r in rw.values.tolist())
        tex = ("% T38 related-work summary (from 00_RESEARCH/literature/literature_review.csv)\n"
               "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{3.1cm}>{\\raggedright\\arraybackslash}p{2.0cm}"
               ">{\\raggedright\\arraybackslash}p{2.9cm}>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{3.0cm}}\n\\toprule\n"
               + " & ".join(rw.columns) + " \\\\\n\\midrule\n" + rows + " \\\\\n\\bottomrule\n\\end{tabular}\n")
        (L / "T38_related_work_summary.tex").write_text(tex, encoding="utf-8")
        status["T38_related_work_summary"] = "OK"
    except Exception as e:
        status["T38_related_work_summary"] = f"NOT_RUN: {e}"
    R = "07_RESULTS/real_world/"
    mr = _rd(root, R + "model_results.csv")
    if mr is not None:
        put("T39_real_world_results", mr[["model", "val_auc", "internal_auc", "internal_ap", "temporal_auc", "temporal_ap",
                                          "temporal_auc_unseen_domains", "temporal_brier"]], "Track C results", "l" + "r" * 7)
        put("T41_overfitting_report", mr[["model", "train_auc", "val_auc", "internal_auc", "temporal_auc", "overfit_gap_train_val",
                                          "optimism_val_minus_temporal"]], "Over-fitting control", "l" + "r" * 6)
    else:
        status["T39_real_world_results"] = status["T41_overfitting_report"] = "NOT_RUN: Track C not executed"
    n15 = _rd(root, R + "n15_base_rate_summary.csv")
    if n15 is not None:
        n15 = n15.assign(base_rate=(n15.base_rate * 100).map(lambda v: f"{v:g}%"))
        put("T40_N15_base_rate", n15[["base_rate", "n_benchmarks", "ap", "unweighted_precision_block", "weighted_precision_block",
                                      "unweighted_false_alerts_per_10k_benign", "weighted_false_alerts_per_10k_benign",
                                      "unweighted_fp_violation_rate", "weighted_fp_violation_rate"]], "N15 base-rate benchmarks", "l" + "r" * 8)
    else:
        status["T40_N15_base_rate"] = "NOT_RUN: benchmarks unavailable"
    pr = _rd(root, R + "n19_format_probe.csv")
    if pr is not None and len(pr):
        put("T44_N19_format_probe", pr[["corpus", "n", "format_only_auc", "lo", "hi", "phish_has_scheme", "benign_has_scheme",
                                        "phish_www", "benign_www"]], "N19 format-only probe", "l" + "r" * 8)
    else:
        status["T44_N19_format_probe"] = "NOT_RUN"
    lo_ = _rd(root, R + "n20_loco.csv")
    if lo_ is not None and len(lo_):
        prim = lo_[lo_.view == "canonical"] if "view" in lo_.columns else lo_
        piv = prim.pivot_table(index="test_corpus", columns="model", values="auc").reset_index()
        put("T45_N20_loco", piv, "N20 single / pooled / leave-one-corpus-out AUC", "l" + "r" * (len(piv.columns) - 1))
    else:
        status["T45_N20_loco"] = "NOT_RUN"
    n21 = _rd(root, "07_RESULTS/attachments/n21_provenance_shortcut_probes.csv")
    if n21 is not None and len(n21):
        t = n21.assign(**{"test AUC [95% CI]": [f"{a:.4f} [{lo:.4f}, {hi:.4f}]" if lo == lo else f"{a:.4f}"
                                                 for a, lo, hi in zip(n21.test_auc, n21.test_auc_lo, n21.test_auc_hi)]})
        t = t[["format", "probe", "model", "n_features", "val_auc", "test AUC [95% CI]"]].rename(columns={"val_auc": "val AUC"})
        put("T46_N21_attachment_provenance", t, "N21 provenance probes per attachment format", "lllrrl")
    else:
        status["T46_N21_attachment_provenance"] = "NOT_RUN: no CIC-Trap4Phish feature table"
    rep = _rd(root, "01_DATA_LAKE/14_CONTRACTS/contract_report.csv")
    if rep is not None:
        t = rep.pivot_table(index="layer", columns="status", values="check", aggfunc="count").fillna(0).astype(int).reset_index()
        put("T42_data_contracts", t, "Data-contract outcomes")
    src = _rd(root, "01_DATA_LAKE/00_REGISTRY/data_sources.csv")
    if src is not None and len(src):
        inv = src.groupby(["dataset_id", "dataset_name", "license"], dropna=False).agg(files=("sha256", "count"),
                                                                                         bytes=("file_size_bytes", "sum")).reset_index()
        inv["MB"] = (inv.pop("bytes") / 2**20).round(1)
        put("T43_dataset_inventory", inv, "Dataset inventory with licences (SHA-256 per file in SHA256SUMS.txt)")
    (T / "table_status_v14.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status


def make_all_v14(st) -> dict:
    root = Path(st.cfg.root)
    out = {}
    real = getattr(st, "real", None)
    real = real if isinstance(real, dict) and "dev" in real else None
    for fn in (lambda: fig_v14_pipeline(root), lambda: fig_governance(root), lambda: fig_overfitting(root), lambda: fig_n15(root),
               lambda: fig_n16(root), lambda: fig_n17_n18(root), lambda: fig_corpora(real, root), lambda: fig_curves(real, root),
               lambda: fig_contracts(root), lambda: fig_n19(root), lambda: fig_n20(root), lambda: fig_n21(root)):
        try:
            r = fn()
            out[r if not str(r).startswith("NOT_RUN") else f"skip{len(out)}"] = "OK" if not str(r).startswith("NOT_RUN") else r
        except Exception as e:
            out[f"error{len(out)}"] = f"FAILED: {type(e).__name__}: {e}"
    out["tables"] = make_tables_v14(root)
    try:
        from .figures import fig_contribution_summary
        out[fig_contribution_summary(root)] = "OK"
    except Exception as e:
        out["F40"] = f"FAILED: {e}"
    try:
        from .realworld import red_flag_audit
        rf = red_flag_audit(root)
        out["red_flags"] = {"n": int(len(rf)), "model_claims": int((rf.kind.str.startswith("MODEL")).sum()) if len(rf) else 0}
    except Exception as e:
        out["red_flags"] = f"FAILED: {e}"
    lat = root / "10_PAPER_LATEX" / "figures"
    lat.mkdir(parents=True, exist_ok=True)
    import shutil
    for p in [*(root / "08_FIGURES").glob("F49*.pdf"), *(root / "08_FIGURES").glob("F5*.pdf"), *(root / "08_FIGURES").glob("F6*.pdf")]:
        shutil.copy(p, lat / p.name)
    (root / "08_FIGURES" / "figure_status_v14.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out
