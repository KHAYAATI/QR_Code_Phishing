"""Publication figures (F01–F44) generated ONLY from executed-experiment artifacts in 07_RESULTS (+ in-memory state when
available). Architecture / pipeline diagrams are drawn programmatically. A figure whose inputs do not exist is reported
NOT_RUN — never fabricated. Every figure is exported as PDF + SVG + PNG (300 dpi), colour-blind-safe (Okabe–Ito)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, YELLOW, BLACK = OI
GREY = "#8C8C8C"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.prop_cycle": plt.cycler(color=OI),
                     "savefig.dpi": 300, "figure.dpi": 110, "font.family": "DejaVu Sans", "axes.grid": False})
CLASS_COL = {0: BLUE, 1: RED}
CLASS_NAME = {0: "benign", 1: "phishing"}


def _save(fig, root, name):
    out = Path(root) / "08_FIGURES"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    return name


def contribution_summary_fig(root):
    """F40 — verdict of every contribution, read from the novelty registry. v1.7: drawn AFTER the verdicts are written
    (stage_finalize used to draw it first, so the GPU run's paper showed 27 contributions as NOT_RUN although every one had
    a verdict); also redrawn at the very end of 21c."""
    n = pd.read_csv(Path(root) / "00_RESEARCH/novelty_registry/novelty_registry.csv", dtype=str).fillna("")
    st_ = n.validation_status.str.extract(r"^([A-Z_]+)")[0].fillna("NOT_RUN")
    col = {"SUPPORTED": GREEN, "NOT_SUPPORTED": RED, "COMPLETED": BLUE, "NO_BIAS_DETECTED": GREEN, "NOT_RUN": GREY, "VIOLATED": RED,
           "PARTIALLY_SUPPORTED": ORANGE}
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 0.18 * len(n) + 1), gridspec_kw={"width_ratios": [2.3, 1]})
    ax[0].barh(n.contribution_id + "  " + n.contribution_name.str[:42], 1, color=[col.get(s, GREY) for s in st_])
    for i, (s, cl) in enumerate(zip(st_, n.classification)):
        ax[0].text(0.02, i, f"{s} · {cl}", va="center", fontsize=5.6, color="white", fontweight="bold")
    ax[0].set_xticks([]); ax[0].invert_yaxis(); ax[0].tick_params(axis="y", labelsize=5.8)
    ax[0].set_title("Contribution validation (from executed results)")
    vc = st_.value_counts()
    w, _ = ax[1].pie(vc.values, colors=[col.get(k, GREY) for k in vc.index], startangle=90, counterclock=False,
                     wedgeprops={"edgecolor": "white", "width": 0.5})
    ax[1].legend(w, [f"{k.replace('_', ' ').lower()} ({v})" for k, v in vc.items()], loc="upper center", bbox_to_anchor=(0.5, 0.02),
                 frameon=False, fontsize=6.5, ncol=1)
    ax[1].set_title(f"{len(n)} contributions", fontsize=8)
    return fig


def fig_contribution_summary(root):
    return _save(contribution_summary_fig(root), root, "F40_contribution_summary")


def _panel(ax, letter):
    ax.text(-0.12, 1.05, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def _box(ax, x, y, w, h, text, fc="#FFFFFF", ec=BLUE, fs=7.2, bold=False, lw=1.1, tc=BLACK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc,
            wrap=True)


def _arrow(ax, a, b, col=GREY, style="-|>", lw=1.0, ls="-", rad=0.0, text=None, fs=6.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, color=col, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.012, text, fontsize=fs, ha="center", color=col)


def _canvas(w=7.2, h=4.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _tint(c, a=0.13):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def fig_architecture():
    """F01 — global CIPHER-QR architecture."""
    fig, ax = _canvas(7.4, 4.6)
    ax.text(0.5, 0.97, "CIPHER-QR — global architecture", ha="center", fontsize=10, fontweight="bold")
    for i, (t, c) in enumerate([("QR image\n(e-mail / PDF / photo)", BLUE), ("Context text\n(e-mail body, OCR)", PURPLE),
                                ("Metadata\n(availability, source)", GREY)]):
        _box(ax, 0.01, 0.72 - i * 0.2, 0.15, 0.13, t, fc=_tint(c), ec=c)
    _box(ax, 0.21, 0.80, 0.17, 0.11, "Multi-decoder extraction\nZXing · OpenCV · WeChat · ZBar", fc=_tint(GREEN), ec=GREEN)
    _box(ax, 0.21, 0.64, 0.17, 0.11, "Decoder reliability (C3)\nagreement · quality", fc=_tint(GREEN), ec=GREEN)
    _box(ax, 0.21, 0.48, 0.17, 0.11, "Payload routing (N4)\nURL · Wi-Fi · payment · text", fc=_tint(GREEN), ec=GREEN)
    _box(ax, 0.21, 0.30, 0.17, 0.11, "Hashed n-grams /\nmultilingual encoder", fc=_tint(PURPLE), ec=PURPLE)
    for y0 in (0.785, 0.785):
        _arrow(ax, (0.16, y0), (0.21, 0.855))
    _arrow(ax, (0.16, 0.785), (0.21, 0.695))
    _arrow(ax, (0.295, 0.80), (0.295, 0.75))
    _arrow(ax, (0.295, 0.64), (0.295, 0.59))
    _arrow(ax, (0.16, 0.585), (0.21, 0.355))
    ax.add_patch(FancyBboxPatch((0.43, 0.25), 0.26, 0.68, boxstyle="round,pad=0.01", fc=_tint(BLUE, 0.06), ec=BLUE, lw=1.3))
    ax.text(0.56, 0.905, "CIPHERNet (C4)", ha="center", fontsize=8.5, fontweight="bold", color=BLUE)
    for i, (t, c) in enumerate([("Visual risk branch  h_risk\n(invariance loss on twins)", RED), ("Quality branch\n(no invariance)", ORANGE),
                                ("Payload branch\nchar-CNN", GREEN), ("Context branch", PURPLE), ("Availability / meta", GREY)]):
        _box(ax, 0.45, 0.78 - i * 0.105, 0.13, 0.085, t, fc=_tint(c), ec=c, fs=6.3)
    _box(ax, 0.60, 0.44, 0.08, 0.30, "Reliability-\ngated\nfusion", fc="#FFFFFF", ec=BLUE, fs=6.5, bold=True)
    for i in range(5):
        _arrow(ax, (0.58, 0.82 - i * 0.105), (0.60, 0.59), lw=0.7)
    _box(ax, 0.45, 0.27, 0.23, 0.07, "P(phishing | evidence subset)", fc=_tint(BLUE, 0.2), ec=BLUE, fs=6.8, bold=True)
    _arrow(ax, (0.64, 0.44), (0.60, 0.34))
    _arrow(ax, (0.38, 0.855), (0.45, 0.80))
    _arrow(ax, (0.38, 0.69), (0.45, 0.69))
    _arrow(ax, (0.38, 0.535), (0.45, 0.60))
    _arrow(ax, (0.38, 0.355), (0.45, 0.47))
    _arrow(ax, (0.16, 0.385), (0.45, 0.37), rad=-0.15)
    _box(ax, 0.74, 0.78, 0.24, 0.12, "Progressive evidence acquisition (C6)\nVoI policy · conformal stopping (N6)", fc=_tint(ORANGE), ec=ORANGE)
    _box(ax, 0.74, 0.60, 0.24, 0.12, "Contradiction graph (C5)\nsupports · contradicts · unknown", fc=_tint(PURPLE), ec=PURPLE)
    _box(ax, 0.74, 0.42, 0.24, 0.12, "State-conditional calibration (N5)\n+ conformal risk control (C7)", fc=_tint(SKY), ec=SKY)
    _arrow(ax, (0.86, 0.78), (0.86, 0.72))
    _arrow(ax, (0.86, 0.60), (0.86, 0.54))
    _arrow(ax, (0.69, 0.305), (0.74, 0.46))
    _arrow(ax, (0.74, 0.84), (0.69, 0.84), col=ORANGE, ls="--", text="acquire", fs=5.8)
    for i, (t, c) in enumerate([("ALLOW", GREEN), ("BLOCK", RED), ("ABSTAIN", ORANGE)]):
        _box(ax, 0.745 + i * 0.082, 0.27, 0.072, 0.07, t, fc=c, ec=c, tc="white", bold=True, fs=6.5)
        _arrow(ax, (0.86, 0.42), (0.78 + i * 0.082, 0.34), lw=0.8)
    _box(ax, 0.74, 0.12, 0.24, 0.1, "Evidence report: available / missing evidence,\nreliability, acquisition trace, reason", fc="#FFFFFF", ec=GREY, fs=6.2)
    _arrow(ax, (0.86, 0.27), (0.86, 0.22))
    _box(ax, 0.01, 0.03, 0.68, 0.14, "Audit layer — CF-QRBench twins (C1) · shortcut audit (C2, N1, N2, N7–N10) · leakage-audited splits (C8)\n"
         "· SHA-256 provenance & lineage · grouped bootstrap statistics · drift monitoring (C17)", fc=_tint(GREY, 0.12), ec=GREY, fs=6.6)
    _arrow(ax, (0.35, 0.17), (0.56, 0.25), col=GREY, ls=":")
    return fig


def fig_methodology():
    """F02 — research methodology / experimental pipeline (12 phases)."""
    fig, ax = _canvas(7.4, 3.2)
    ax.text(0.5, 0.96, "Research methodology and experimental pipeline", ha="center", fontsize=10, fontweight="bold")
    steps = [("01", "Acquisition", "Zenodo · HF · GitHub\nSHA-256 + provenance", BLUE), ("02", "Data audit", "duplicates · labels\nN3 re-encoding", BLUE),
             ("03", "Frozen splits", "connected-component\ngroups (C8)", BLUE), ("04", "CF-QRBench", "semantic-preserving\n& changing twins (C1)", RED),
             ("05", "Baselines", "ML · DL · Transformer\nfusion", GREEN), ("06", "Shortcut audit", "length · mask · re-render\n(C2, N1, N2, N7–N10)", RED),
             ("07", "CIPHERNet", "invariant multimodal\nlearning (C4)", GREEN), ("08", "Policy learning", "VoI acquisition\n(C6, N6)", ORANGE),
             ("09", "Calibration", "state-conditional CRC\n(C7, N5)", ORANGE), ("10", "Frozen evaluation", "internal · external ·\nrobustness · missing", PURPLE),
             ("11", "Statistics", "grouped bootstrap ·\nHolm · DeLong", PURPLE), ("12", "Paper assets", "figures · tables ·\nLaTeX · release", GREY)]
    for k, (n, t, sub, c) in enumerate(steps):
        r, col = divmod(k, 6)
        x = 0.01 + col * 0.165
        y = 0.52 - r * 0.42
        x_draw = x if r == 0 else 0.01 + (5 - col) * 0.165
        _box(ax, x_draw, y, 0.145, 0.3, "", fc=_tint(c), ec=c)
        ax.text(x_draw + 0.0725, y + 0.24, f"{n}  {t}", ha="center", fontsize=7.2, fontweight="bold", color=c)
        ax.text(x_draw + 0.0725, y + 0.1, sub, ha="center", fontsize=6.1)
        if k < 11:
            if col < 5:
                xa = x_draw + 0.145 if r == 0 else x_draw
                xb = xa + 0.02 if r == 0 else xa - 0.02
                _arrow(ax, (xa, y + 0.15), (xb, y + 0.15))
            else:
                _arrow(ax, (x_draw + 0.0725, y), (x_draw + 0.0725, y - 0.12))
    return fig


def fig_datalake(st=None):
    """F03 — data-lake architecture with live counts when available."""
    root = Path(st.cfg.root) if st is not None else None
    n_raw = n_gold = "?"
    if root is not None:
        dm = root / "01_DATA_LAKE/09_MANIFESTS/download_manifest.parquet"
        n_raw = len(pd.read_parquet(dm)) if dm.exists() else "?"
        sm = root / "01_DATA_LAKE/09_MANIFESTS/sample_manifest.parquet"
        n_gold = len(pd.read_parquet(sm)) if sm.exists() else "?"
    fig, ax = _canvas(7.4, 3.4)
    ax.text(0.5, 0.96, "Data-lake architecture (immutable raw → bronze → silver → gold)", ha="center", fontsize=10, fontweight="bold")
    srcs = ["Zenodo\n(PhishVN)", "Hugging Face\n(PhreshPhish)", "GitHub\n(Trad & Chehab)", "UCI\n(PhiUSIIL)", "Manual\n(CIC-Trap4Phish)"]
    for i, t in enumerate(srcs):
        _box(ax, 0.01, 0.74 - i * 0.165, 0.12, 0.12, t, fc=_tint(GREY, 0.15), ec=GREY, fs=6.3)
        _arrow(ax, (0.13, 0.80 - i * 0.165), (0.17, 0.5))
    layers = [("01 RAW IMMUTABLE", f"{n_raw} files\nSHA-256 · publisher checksum\nsafe extraction", BLACK),
              ("02 BRONZE", "parsed records\n32-column schema", ORANGE), ("03 SILVER", "cleaned · decoded\nquarantine · N3 check", GREY),
              ("04 GOLD", f"{n_gold} samples\ndeduplicated · grouped\nlineage ids", "#B8860B")]
    for i, (t, s, c) in enumerate(layers):
        x = 0.17 + i * 0.165
        _box(ax, x, 0.32, 0.145, 0.36, "", fc=_tint(c, 0.18), ec=c, lw=1.3)
        ax.text(x + 0.0725, 0.62, t, ha="center", fontsize=7, fontweight="bold")
        ax.text(x + 0.0725, 0.45, s, ha="center", fontsize=6.2)
        if i < 3:
            _arrow(ax, (x + 0.145, 0.5), (x + 0.165, 0.5), col=BLACK)
    _arrow(ax, (0.80, 0.5), (0.84, 0.5), col=BLACK)
    for i, t in enumerate(["08 SPLITS\ntrain · val · calib · test\nexternal · twins", "06 COUNTERFACTUAL\nCF-QRBench (on demand)", "07 ROBUSTNESS\ncorruption lineage"]):
        _box(ax, 0.845, 0.66 - i * 0.2, 0.15, 0.15, t, fc=_tint(BLUE), ec=BLUE, fs=6.1)
    _box(ax, 0.17, 0.05, 0.64, 0.17, "09 MANIFESTS · 10 PROVENANCE (provenance.jsonl, lineage.parquet) · 11 CHECKSUMS (SHA256SUMS.txt) · "
         "12 QUARANTINE · 13 DOCUMENTATION\nParquet / Arrow · frozen split hashes · deterministic manifests", fc=_tint(PURPLE, 0.1), ec=PURPLE, fs=6.4)
    return fig


def fig_provenance(st):
    """F04 — dataset provenance & acquisition status (registry + manifest)."""
    root = Path(st.cfg.root)
    reg = json.loads((root / "01_DATA_LAKE/00_REGISTRY/dataset_registry.json").read_text(encoding="utf-8"))["datasets"]
    stat_p = root / "01_DATA_LAKE/00_REGISTRY/acquisition_status.json"
    stat = json.loads(stat_p.read_text(encoding="utf-8")) if stat_p.exists() else {}
    ncol = 4
    nrow = max(1, -(-len(reg) // ncol))
    fig, ax = _canvas(7.4, 0.9 + 1.0 * nrow)
    ax.text(0.5, 0.97, "Dataset provenance and acquisition status", ha="center", fontsize=10, fontweight="bold")
    colmap = {"COMPLETED": GREEN, "FAILED": RED, "BLOCKED": ORANGE, "NOT_APPLICABLE": GREY}
    prl = {"peer_reviewed": "peer-reviewed", "preprint": "preprint", "data_record": "data record",
           "not_applicable": "community feed", "unpublished": "unpublished", "this_work": "this work"}
    step = 0.90 / nrow
    bh = step * 0.86
    for i, d in enumerate(reg):
        s = str(stat.get(d["dataset_id"], "NOT_ATTEMPTED"))
        key = next((k for k in colmap if s.startswith(k)), "NOT_APPLICABLE")
        c = colmap[key] if s != "NOT_ATTEMPTED" else GREY
        r, col = divmod(i, ncol)
        x, y = 0.02 + col * 0.245, 0.92 - (r + 1) * step
        review = prl.get(d.get("peer_review_status"), "peer-reviewed" if d.get("peer_reviewed") else "not peer-reviewed")
        if d.get("status") in ("withdrawn", "cited_only"):
            review += f" · {d['status'].replace('_', ' ')}"
        _box(ax, x, y, 0.225, bh, "", fc=_tint(c, 0.15), ec=c, lw=1.2)
        ax.text(x + 0.112, y + bh * 0.76, f"{d['dataset_id']}  " + (d['name'] if len(d['name']) <= 20 else d['name'][:19] + "…"), ha="center", fontsize=6.0, fontweight="bold")
        ax.text(x + 0.112, y + bh * 0.38, f"{str(d.get('license', ''))[:32]}\n{review}", ha="center", fontsize=5.8)
        ax.text(x + 0.112, y + bh * 0.08, (s.split(':')[0] if s != "NOT_ATTEMPTED" else "not attempted")[:30], ha="center", fontsize=6, color=c, fontweight="bold")
    return fig


def fig_causal_dag():
    """F09 — causal hypothesis: rendering factors should not affect the label."""
    fig, ax = _canvas(5.6, 3.0)
    nodes = {"U": (0.22, 0.72, "Payload U\n(URL semantics)", GREEN), "Z": (0.22, 0.22, "Rendering Z\nversion · ECC · mask ·\ngenerator · style", ORANGE),
             "X": (0.55, 0.47, "QR symbol\nX = G(U, Z)", BLUE), "Y": (0.86, 0.72, "Label Y\n(phishing)", RED),
             "L": (0.55, 0.88, "length |U|", GREY)}
    for k, (x, y, t, c) in nodes.items():
        _box(ax, x - 0.11, y - 0.09, 0.22, 0.18, t, fc=_tint(c), ec=c, fs=6.6)
    _arrow(ax, (0.33, 0.70), (0.44, 0.52), col=BLACK)
    _arrow(ax, (0.33, 0.25), (0.44, 0.42), col=BLACK)
    _arrow(ax, (0.33, 0.76), (0.75, 0.74), col=BLACK, text="causal (security signal)")
    _arrow(ax, (0.33, 0.80), (0.44, 0.88), col=GREY)
    _arrow(ax, (0.62, 0.80), (0.62, 0.56), col=RED, ls="--", text="")
    ax.text(0.70, 0.66, "shortcut:\nlength / mask leak\nthrough X (N1, N7)", fontsize=6.2, color=RED)
    _arrow(ax, (0.33, 0.20), (0.80, 0.62), col=GREY, ls=":", rad=0.25)
    ax.text(0.62, 0.20, "should be independent of Y\n(tested by twins: C1, N8, N10)", fontsize=6.2, color=GREY)
    ax.text(0.5, 0.97, "Causal hypothesis behind CF-QRBench", ha="center", fontsize=10, fontweight="bold")
    return fig


def fig_ciphernet():
    """F14 — CIPHERNet multimodal representation architecture and losses."""
    fig, ax = _canvas(7.4, 3.6)
    ax.text(0.5, 0.97, "CIPHERNet: reliability-gated multimodal network with risk-branch invariance", ha="center", fontsize=10, fontweight="bold")
    rows = [("x  (64×64 QR)", "VisualCNN-risk\n4 conv blocks → 128", "h_risk", RED), ("x  (64×64 QR)", "VisualCNN-quality\n(width 16) → 32", "h_q", ORANGE),
            ("decoder features (15)", "MLP 32", "h_rel", GREEN), ("payload chars (≤200)", "CharCNN k=3,5,7 → 128", "h_pay", GREEN),
            ("context (hashed 3-grams 512)", "Linear 128", "h_ctx", PURPLE), ("mask m ∈ {0,1}^4 + meta", "MLP 32", "h_meta", GREY)]
    for i, (inp, enc, h, c) in enumerate(rows):
        y = 0.80 - i * 0.125
        _box(ax, 0.01, y, 0.17, 0.09, inp, fc="#FFFFFF", ec=GREY, fs=6.2)
        _box(ax, 0.22, y, 0.18, 0.09, enc, fc=_tint(c), ec=c, fs=6.2)
        _box(ax, 0.44, y + 0.015, 0.07, 0.06, h, fc=_tint(c, 0.3), ec=c, fs=6.5, bold=True)
        _arrow(ax, (0.18, y + 0.045), (0.22, y + 0.045))
        _arrow(ax, (0.40, y + 0.045), (0.44, y + 0.045))
        _arrow(ax, (0.51, y + 0.045), (0.58, 0.50), lw=0.6)
    _box(ax, 0.58, 0.36, 0.13, 0.28, "gates g = σ(W[h_rel, m])\n×\nreliability r̂ on payload\n→ concat", fc="#FFFFFF", ec=BLUE, fs=6.2)
    _box(ax, 0.75, 0.42, 0.1, 0.16, "MLP 128\n→ logit", fc=_tint(BLUE, 0.2), ec=BLUE, fs=6.5, bold=True)
    _arrow(ax, (0.71, 0.5), (0.75, 0.5))
    _box(ax, 0.88, 0.45, 0.11, 0.1, "P(phish)", fc=BLUE, ec=BLUE, tc="white", bold=True)
    _arrow(ax, (0.85, 0.5), (0.88, 0.5))
    losses = ("ℒ = ℒ_cls + λ_inv‖h_risk(x) − h_risk(x^cf)‖² + λ_con ℒ_SupCon + λ_rel ℒ_rel\n"
              "invariance only on h_risk · quality branch free to see rendering · modality dropout 0.3 · Group-DRO option")
    _box(ax, 0.55, 0.06, 0.44, 0.17, losses, fc=_tint(RED, 0.08), ec=RED, fs=6.2)
    _arrow(ax, (0.475, 0.86), (0.60, 0.23), col=RED, ls="--", rad=-0.3)
    return fig


def fig_evidence_graph(st=None):
    """F15 — typed evidence contradiction graph (+ observed edge-type counts)."""
    sig = None
    if st is not None:
        p = Path(st.cfg.root) / "07_RESULTS/evidence_graph/graph_significance.json"
        sig = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    pos = {"QR image": (0.15, 0.8), "payload": (0.5, 0.85), "domain": (0.85, 0.75), "claimed org": (0.85, 0.35),
           "context text": (0.5, 0.15), "requested action": (0.15, 0.25), "decoder reliability": (0.5, 0.5), "availability": (0.15, 0.52)}
    for k, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.075, fc=_tint(BLUE, 0.2), ec=BLUE))
        ax.text(x, y, k.replace(" ", "\n"), ha="center", va="center", fontsize=5.8)
    E = [("QR image", "payload", "supports", GREEN), ("decoder reliability", "payload", "unreliable", ORANGE),
         ("claimed org", "domain", "contradicts", RED), ("availability", "context text", "unavailable", GREY),
         ("requested action", "payload", "related", PURPLE), ("claimed org", "payload", "unknown", SKY)]
    for a, b, t, c in E:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        _arrow(ax, (x1, y1), (x2, y2), col=c, lw=1.2, rad=0.1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.03, t, fontsize=5.6, color=c, ha="center")
    ax.set_title("Evidence slots and typed edges (C5)")
    ax2 = axs[1]
    if sig and sig.get("edge_type_counts_test"):
        cnt = pd.Series(sig["edge_type_counts_test"]).sort_values()
        cols = {"supports": GREEN, "contradicts": RED, "unknown": SKY, "unavailable": GREY, "unreliable": ORANGE, "related": PURPLE}
        ax2.barh(cnt.index, cnt.values, color=[cols.get(k, GREY) for k in cnt.index])
        ax2.set_xlabel("edges in internal test graphs")
        ax2.set_title("Observed edge types")
    else:
        ax2.axis("off")
    return fig


def _load(root, rel):
    p = Path(root) / "07_RESULTS" / rel
    if p.suffix == ".npz":
        return np.load(p, allow_pickle=False)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    return pd.read_csv(p)


def make_all(st) -> dict:
    root, made = Path(st.cfg.root), {}

    def attempt(name, fn):
        try:
            made[name] = _save(fn(), root, name)
        except Exception as e:
            made[name] = f"NOT_RUN: {type(e).__name__}: {str(e)[:90]}"

    A = lambda n: _load(root, f"arrays/{n}.npz")

    attempt("F01_global_architecture", fig_architecture)
    attempt("F02_research_methodology", fig_methodology)
    attempt("F03_data_lake_architecture", lambda: fig_datalake(st))
    attempt("F04_dataset_provenance", lambda: fig_provenance(st))
    attempt("F09_causal_hypothesis", fig_causal_dag)
    attempt("F14_ciphernet_architecture", fig_ciphernet)
    attempt("F15_evidence_graph", lambda: fig_evidence_graph(st))

    def f05():
        d = A("data")
        y, sp = d["y"], d["split"]
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
        cnt = pd.Series(y).map(CLASS_NAME).value_counts()
        ax[0].pie(cnt.values, labels=[f"{k}\n{v:,}" for k, v in cnt.items()], colors=[CLASS_COL[0] if k == "benign" else CLASS_COL[1] for k in cnt.index],
                  autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 7})
        ax[0].set_title("Class balance (Gold)")
        sc = pd.Series(sp).value_counts().reindex(["train", "validation", "calibration", "test_internal"]).dropna()
        ax[1].pie(sc.values, labels=[f"{k}\n{int(v):,}" for k, v in sc.items()], colors=[BLUE, ORANGE, GREEN, RED][:len(sc)], autopct="%1.0f%%",
                  startangle=90, wedgeprops={"edgecolor": "white", "width": 0.45}, textprops={"fontsize": 6.5})
        ax[1].set_title("Split allocation")
        tab = pd.crosstab(pd.Series(sp, name="split"), pd.Series(y, name="y")).reindex(sc.index)
        tab.plot.bar(stacked=True, ax=ax[2], color=[CLASS_COL[0], CLASS_COL[1]], rot=20, width=0.7)
        ax[2].legend(["benign", "phishing"], frameon=False)
        ax[2].set_ylabel("samples"); ax[2].set_title("Class balance per split")
        for a, l in zip(ax, "abc"):
            _panel(a, l)
        return fig
    attempt("F05_class_distributions", f05)

    def f06():
        om = _load(root, "leakage/overlap_matrix.csv")
        om["pair"] = om.split_a.str.replace("test_internal", "test") + " × " + om.split_b.str.replace("test_internal", "test")
        piv = om.pivot(index="key", columns="pair", values="n_overlap")
        fig, ax = plt.subplots(figsize=(7, 2.2))
        im = ax.imshow(piv.values, cmap="Reds", vmin=0, vmax=max(1, piv.values.max()), aspect="auto")
        ax.set_yticks(range(len(piv.index)), piv.index); ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=25, ha="right")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, int(piv.values[i, j]), ha="center", va="center", fontsize=7)
        rnd = None
        regp = root / "06_EXPERIMENTS/experiment_registry.json"
        if regp.exists():
            rnd = json.loads(regp.read_text(encoding="utf-8")).get("E04_leakage_split", {}).get("diagnostic_random_split_domain_overlap")
        ax.set_title(f"Cross-split overlap after grouped partitioning (all zeros = leakage-free); random split would share {rnd} domain keys")
        fig.colorbar(im, ax=ax, fraction=0.03)
        return fig
    attempt("F06_split_overlap_heatmap", f06)

    def f07():
        s = _load(root, "leakage/split_statistics.csv").set_index("assigned_split").reindex(["train", "validation", "calibration", "test_internal"])
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
        ax[0].bar(s.index.str.replace("_internal", ""), s.n, color=[BLUE, ORANGE, GREEN, RED]); ax[0].set_ylabel("samples")
        ax2 = ax[0].twinx(); ax2.plot(s.index.str.replace("_internal", ""), s.pos_rate, "ko-", ms=3); ax2.set_ylim(0, 1); ax2.set_ylabel("phishing rate")
        ax2.spines["right"].set_visible(True)
        ax[1].bar(s.index.str.replace("_internal", ""), s.n_groups, color=GREY, label="leakage groups")
        ax[1].bar(s.index.str.replace("_internal", ""), s.n_domains, color=PURPLE, alpha=0.6, width=0.5, label="domains")
        ax[1].legend(frameon=False); ax[1].set_title("Groups / domains per split")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F07_leakage_free_partitioning", f07)

    def f08():
        a = A("twins_in_style")
        ep, et = a["examples_parent"], a["examples_twin"]
        n = min(4, len(ep))
        fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
        for k in range(n):
            ax[0, k].imshow(ep[k], cmap="gray"); ax[0, k].axis("off"); ax[0, k].set_title(f"original  p={a['p_parent'][k]:.2f}", fontsize=6.5)
            ax[1, k].imshow(et[k], cmap="gray"); ax[1, k].axis("off"); ax[1, k].set_title(f"twin  p={a['p_twin'][k]:.2f}", fontsize=6.5)
        fig.suptitle("CF-QRBench: same payload U, different rendering Z (visual CNN scores)", fontsize=8)
        return fig
    attempt("F08_counterfactual_twins", f08)

    def f10():
        sa = _load(root, "counterfactual/shortcut_audit.json")
        b = _load(root, "baselines/baseline_results.csv")
        names, vals = ["length only", "QR metadata only", "mask only"], [sa["length_only"]["auc"], sa["metadata_only"]["auc"], sa.get("mask_only_auc", np.nan)]
        for f, m, lab in [("pixel32", "LightGBM", "pixel LightGBM"), ("image64", "VisualCNN", "VisualCNN"), ("char_tfidf_2-5", "LogReg", "URL char-TF-IDF")]:
            q = b[(b.features == f) & (b.model == m)]
            if len(q):
                names.append(lab); vals.append(float(q.roc_auc.iloc[0]))
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
        cols = [GREY, GREY, GREY, RED, RED, GREEN][:len(vals)]
        ax[0].barh(names, vals, color=cols); ax[0].axvline(.5, color="k", lw=.6, ls=":"); ax[0].set_xlim(.4, 1)
        for i, v in enumerate(vals):
            ax[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=6.5)
        ax[0].set_xlabel("test ROC-AUC"); ax[0].set_title("Shortcut probes vs detectors")
        rows = [("unmatched", None), ("length-matched (bins)", sa.get("length_matched_binned")), ("exact length", sa.get("length_matched_exact"))]
        x = np.arange(3)
        unm = [vals[names.index("VisualCNN")] if "VisualCNN" in names else np.nan, vals[names.index("pixel LightGBM")] if "pixel LightGBM" in names else np.nan,
               vals[names.index("URL char-TF-IDF")] if "URL char-TF-IDF" in names else np.nan]
        series = {"VisualCNN": [unm[0]] + [r["visualcnn_auc"] if r else np.nan for _, r in rows[1:]],
                  "pixel LightGBM": [unm[1]] + [r["pixel_lgbm_auc"] if r else np.nan for _, r in rows[1:]],
                  "URL char-TF-IDF": [unm[2]] + [r["url_tfidf_auc"] if r else np.nan for _, r in rows[1:]]}
        for (k, v), c, mk in zip(series.items(), [RED, ORANGE, GREEN], "osD"):
            ax[1].plot(x, v, marker=mk, color=c, label=k)
        ax[1].set_xticks(x, [r[0] for r in rows]); ax[1].axhline(.5, color="k", lw=.6, ls=":"); ax[1].set_ylim(.45, 1)
        ax[1].set_ylabel("test ROC-AUC"); ax[1].legend(frameon=False); ax[1].set_title("Controlling payload length")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F10_visual_shortcut_audit", f10)

    def f11():
        d = A("data")
        y, L, mask, S, names = d["y"], d["L"], d["mask"], d["struct"], list(d["struct_names"])
        fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.5))
        bins = np.linspace(np.log10(max(L.min(), 1)), np.log10(L.max()), 40)
        for c in (0, 1):
            ax[0].hist(np.log10(np.maximum(L[y == c], 1)), bins, alpha=.6, color=CLASS_COL[c], label=CLASS_NAME[c], density=True)
            ax[0].axvline(np.log10(np.median(L[y == c])), color=CLASS_COL[c], ls="--", lw=1)
        ax[0].set_xlabel("log10 payload length"); ax[0].set_ylabel("density"); ax[0].legend(frameon=False); ax[0].set_title("Payload length")
        j = names.index("data_dark_ratio")
        for c in (0, 1):
            ax[1].hist(S[y == c, j], 40, alpha=.6, color=CLASS_COL[c], density=True)
        ax[1].set_xlabel("dark-module ratio (data region)"); ax[1].set_title("QR structure")
        if (mask >= 0).any():
            ct = pd.crosstab(pd.Series(mask[mask >= 0].astype(int), name="mask"), pd.Series(y[mask >= 0], name="y"), normalize="columns")
            ct.plot.bar(ax=ax[2], color=[CLASS_COL[0], CLASS_COL[1]], rot=0, width=0.8)
            ax[2].legend(["benign", "phishing"], frameon=False); ax[2].set_ylabel("share within class"); ax[2].set_title("QR mask pattern (N7)")
        for a, l in zip(ax, "abc"):
            _panel(a, l)
        return fig
    attempt("F11_qr_metadata_distributions", f11)

    def f12():
        d = _load(root, "decoder_reliability/decoder_vs_degradation.csv")
        d = d[d.corruption != "none"].groupby(["decoder", "corruption"]).exact.mean().unstack()
        fig, ax = plt.subplots(figsize=(7, 2.2))
        im = ax.imshow(d.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(d.index)), d.index); ax.set_xticks(range(len(d.columns)), d.columns, rotation=30, ha="right")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if d.values[i, j] < .6 else "k")
        fig.colorbar(im, ax=ax, label="exact payload rate"); ax.set_title("Decoder reliability under degradation (C3)")
        return fig
    attempt("F12_decoder_reliability_heatmap", f12)

    def f13():
        d = _load(root, "decoder_reliability/decoder_vs_degradation.csv")
        g = d.groupby(["decoder", "severity"]).exact.mean().unstack(0)
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
        for c, m in zip(g.columns, "osD^"):
            ax[0].plot(g.index, g[c], marker=m, label=c)
        ax[0].set_xlabel("corruption severity (0 = clean)"); ax[0].set_ylabel("exact payload rate"); ax[0].legend(frameon=False); ax[0].set_ylim(0, 1.02)
        s = _load(root, "decoder_reliability/decoder_strategies.csv")
        ax[1].bar(s.strategy, s.exact_payload, color=BLUE)
        ax3 = ax[1].twinx(); ax3.plot(s.strategy, s.latency_p50_ms, "o-", color=ORANGE); ax3.set_ylabel("median latency (ms)", color=ORANGE)
        ax3.spines["right"].set_visible(True)
        ax[1].set_ylabel("exact payload (print-scan sev. 3)"); ax[1].set_title("Decoding strategies")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F13_decoder_success_vs_degradation", f13)

    def f16():
        a, b = A("ciml_standard"), A("ciml_ciml_reliability_aware")
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
        from sklearn.decomposition import PCA
        for axi, arr, t in [(ax[0], a, "standard training"), (ax[1], b, "CIML (risk-branch invariance)")]:
            Z = PCA(2, random_state=0).fit_transform(np.r_[arr["emb_b"], arr["emb_a"]])
            n = len(arr["emb_b"])
            for i in range(min(n, 120)):
                axi.plot([Z[i, 0], Z[n + i, 0]], [Z[i, 1], Z[n + i, 1]], color=GREY, lw=0.3, alpha=0.6)
            axi.scatter(Z[:n, 0], Z[:n, 1], s=5, color=BLUE, label="original")
            axi.scatter(Z[n:, 0], Z[n:, 1], s=5, color=ORANGE, label="twin")
            dist = np.linalg.norm(arr["emb_a"] - arr["emb_b"], axis=1).mean()
            axi.set_title(f"{t}\nmean twin distance = {dist:.2f}"); axi.set_xticks([]); axi.set_yticks([])
        ax[0].legend(frameon=False)
        return fig
    attempt("F16_counterfactual_embeddings", f16)

    def f17():
        hs = sorted((root / "07_RESULTS/baselines").glob("history_*_s*.csv"))
        hc = sorted((root / "07_RESULTS/invariant_learning").glob("history_*.csv"))
        if not hs and not hc:
            raise FileNotFoundError("no training histories")
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for p, c in zip(hs, OI * 3):
            h = pd.read_csv(p)
            lab = p.stem.replace("history_", "")
            ax[0].plot(h.epoch + 1, h.train_loss, "-", color=c, label=f"{lab} train")
            ax[0].plot(h.epoch + 1, h.val_nll, "--", color=c, label=f"{lab} val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE / NLL"); ax[0].legend(frameon=False, fontsize=5.5, ncol=2); ax[0].set_title("Deep baselines")
        for p, c in zip(hc, OI * 2):
            h = pd.read_csv(p)
            ax[1].plot(h.epoch + 1, h.val_nll, "o-", ms=3, color=c, label=p.stem.replace("history_", ""))
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation NLL"); ax[1].legend(frameon=False, fontsize=5.5); ax[1].set_title("CIPHERNet variants")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F17_training_curves", f17)

    def _preds():
        z = _load(root, "baselines/raw_predictions_test.npz")
        y = z["y_test"]
        keys = [("char_tfidf__LogReg", "URL char-TF-IDF LR"), ("CharCNN__torch", "CharCNN"), ("CharTransformer__torch", "CharTransformer"),
                ("lexical__LightGBM", "lexical LightGBM"), ("pixel32__LightGBM", "pixel LightGBM"), ("VisualCNN__torch", "VisualCNN"),
                ("qr_metadata_only__LightGBM", "QR metadata LightGBM"), ("length_only__LogReg", "length only")]
        P = {lab: z[k] for k, lab in keys if k in z.files}
        try:
            c = A("ciml_ciml_reliability_aware")
            if len(c["full_te"]) == len(y):
                P["CIPHERNet (full evidence)"] = c["full_te"]
        except Exception:
            pass
        return y, P

    def f18():
        from sklearn.metrics import confusion_matrix
        y, P = _preds()
        sel = [k for k in ("URL char-TF-IDF LR", "VisualCNN", "pixel LightGBM", "CIPHERNet (full evidence)") if k in P]
        fig, ax = plt.subplots(1, len(sel), figsize=(1.9 * len(sel), 2.1))
        for a, k in zip(np.atleast_1d(ax), sel):
            cm = confusion_matrix(y, (P[k] >= .5).astype(int), labels=[0, 1])
            a.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    a.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center", fontsize=6.5,
                           color="white" if cm[i, j] > cm.max() / 2 else "black")
            a.set_xticks([0, 1], ["benign", "phish"]); a.set_yticks([0, 1], ["benign", "phish"]); a.set_title(k, fontsize=7)
            a.set_xlabel("predicted")
        np.atleast_1d(ax)[0].set_ylabel("true")
        return fig
    attempt("F18_confusion_matrices", f18)

    def f19():
        from sklearn.metrics import auc, roc_curve
        y, P = _preds()
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
        for (k, p), c in zip(P.items(), OI + [GREY, "#8B4513"]):
            f, t, _ = roc_curve(y, p)
            for a in ax:
                a.plot(f, t, color=c, lw=1.1, label=f"{k} ({auc(f, t):.3f})")
        ax[0].plot([0, 1], [0, 1], "k:", lw=.6); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend(frameon=False, fontsize=5.6, loc="lower right")
        ax[1].set_xscale("log"); ax[1].set_xlim(1e-3, 1); ax[1].axvline(0.01, color="k", ls=":", lw=.6)
        ax[1].set_xlabel("FPR (log)"); ax[1].set_title("Low-FPR region")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F19_roc_curves", f19)

    def f20():
        from sklearn.metrics import average_precision_score, precision_recall_curve
        y, P = _preds()
        fig, ax = plt.subplots(figsize=(4.2, 3))
        for (k, p), c in zip(P.items(), OI + [GREY, "#8B4513"]):
            pr, rc, _ = precision_recall_curve(y, p)
            ax.plot(rc, pr, color=c, lw=1.1, label=f"{k} (AP {average_precision_score(y, p):.3f})")
        ax.axhline(y.mean(), color="k", ls=":", lw=.6)
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(frameon=False, fontsize=5.5)
        return fig
    attempt("F20_precision_recall_curves", f20)

    def f21():
        sa = _load(root, "counterfactual/shortcut_audit.json")
        b = _load(root, "baselines/raw_predictions_test.npz")
        rows = {"internal test": None, "length-matched (exact)": "length_matched_exact", "in-style twins": "visualcnn_in_style",
                "held-out-style twins": "visualcnn_heldout_style", "canonical re-render (N2)": "N2_canonical_rerender"}
        bres = _load(root, "baselines/baseline_results.csv")
        vis = float(bres[bres.model == "VisualCNN"].roc_auc.iloc[0])
        url = float(bres[(bres.features == "char_tfidf_2-5")].roc_auc.iloc[0])
        M = pd.DataFrame(index=rows.keys(), columns=["VisualCNN", "URL char-TF-IDF"], dtype=float)
        M.loc["internal test"] = [vis, url]
        lm = sa.get("length_matched_exact") or {}
        M.loc["length-matched (exact)"] = [lm.get("visualcnn_auc", np.nan), lm.get("url_tfidf_auc", np.nan)]
        M.loc["in-style twins", "VisualCNN"] = sa.get("visualcnn_in_style", {}).get("auc_on_twins", np.nan)
        M.loc["held-out-style twins", "VisualCNN"] = sa.get("visualcnn_heldout_style", {}).get("auc_on_twins", np.nan)
        M.loc["canonical re-render (N2)", "VisualCNN"] = sa.get("N2_canonical_rerender", {}).get("auc_canonical", np.nan)
        for nid, lab in [("N8", "mask-swap twins (N8)"), ("N10", "ECC twins (N10)")]:
            p = root / f"07_RESULTS/novelty_plugins/{nid}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                M.loc[lab, "VisualCNN"] = r.get("auc_mask_swapped", r.get("auc_ecc_M", np.nan))
        for r_ in M.index[2:]:
            M.loc[r_, "URL char-TF-IDF"] = url if r_ != "length-matched (exact)" else M.loc[r_, "URL char-TF-IDF"]
        ext = root / "07_RESULTS/external_test/external_url_results.csv"
        if ext.exists() and ext.stat().st_size > 5:
            e = pd.read_csv(ext)
            for _, r_ in e[e.subset.isin(["url_disjoint", "domain_disjoint"])].iterrows():
                M.loc[f"{r_.external_set} ({r_.subset})", "URL char-TF-IDF"] = r_.roc_auc
        fig, ax = plt.subplots(figsize=(5, 0.35 * len(M) + 1))
        im = ax.imshow(M.values.astype(float), cmap="RdYlGn", vmin=0.5, vmax=1, aspect="auto")
        ax.set_xticks(range(2), M.columns); ax.set_yticks(range(len(M)), M.index)
        for i in range(M.shape[0]):
            for j in range(2):
                v = M.values[i, j]
                ax.text(j, i, "—" if pd.isna(v) else f"{v:.3f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="ROC-AUC")
        ax.set_title("Generalisation across controlled shifts\n(URL score unchanged by rendering interventions)")
        return fig
    attempt("F21_generalisation_heatmap", f21)

    def f22():
        ext = root / "07_RESULTS/external_test/external_url_results.csv"
        e = pd.read_csv(ext)
        e = e[e.subset.str.startswith("temporal_")]
        if not len(e):
            raise ValueError("no temporal slices (requires timestamped external corpus)")
        fig, ax = plt.subplots(figsize=(5, 2.6))
        for (k, g), c in zip(e.groupby("external_set"), OI):
            ax.plot(g.subset.str.replace("temporal_", ""), g.roc_auc, "o-", color=c, label=k)
        ax.set_ylabel("ROC-AUC (frozen model)"); ax.legend(frameon=False); plt.setp(ax.get_xticklabels(), rotation=30)
        return fig
    attempt("F22_temporal_generalisation", f22)

    def f24():
        d = _load(root, "robustness/robustness.csv")
        fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
        styles = [(c, ls) for ls in ("-", "--") for c in OI[:5]]
        for k, (c, ls) in zip(d.corruption.unique()[1:], styles):
            q = d[d.corruption == k]
            for a_, col in zip(ax, ("decode_success", "ciml_auc", "ciml_brier")):
                a_.plot(q.severity, q[col], marker="o", ls=ls, color=c, label=k, ms=3)
        for a_, lab, l in zip(ax, ("decode success", "CIPHERNet AUC", "CIPHERNet Brier (↓)"), "abc"):
            a_.set_xlabel("severity"); a_.set_ylabel(lab); _panel(a_, l)
        ax[0].legend(fontsize=5.5, frameon=False, ncol=2)
        fig.suptitle("Robustness: ranking survives while decodable; calibration degrades under quality-feature shift", fontsize=8)
        return fig
    attempt("F24_robustness_degradation", f24)

    def f25():
        mm = _load(root, "missing_modalities/missing_modality_results.csv")
        piv = mm.pivot(index="mask", columns="model", values="auc").reindex(["all", "no_payload", "no_image", "none"])
        fig, ax = plt.subplots(figsize=(5, 2.6))
        piv.plot.bar(ax=ax, rot=0, color=OI[:piv.shape[1]], width=0.75)
        ax.set_ylabel("test ROC-AUC"); ax.axhline(.5, color="k", lw=.6, ls=":"); ax.legend(fontsize=6, frameon=False); ax.set_ylim(0.3, 1)
        ax.set_title("Missing-modality evaluation (CIPHERNet masks)")
        return fig
    attempt("F25_missing_modality", f25)

    def f26():
        from sklearn.isotonic import IsotonicRegression

        from .metrics import ece
        from .selective import PlattScaler, TemperatureScaler
        s = A("selective")
        p, y, pc, yc = s["p_full"], s["y"], s["p_cal_full"], s["y_cal"]
        cal = {"raw": p, "temperature": TemperatureScaler().fit(pc, yc).transform(p), "Platt": PlattScaler().fit(pc, yc).transform(p),
               "isotonic": IsotonicRegression(out_of_bounds="clip").fit(pc, yc).predict(p)}
        fig, ax = plt.subplots(1, 2, figsize=(7, 3))
        bins = np.linspace(0, 1, 11)
        ax[0].plot([0, 1], [0, 1], "k:", lw=.8)
        for (k, q), c in zip(cal.items(), [RED, BLUE, GREEN, PURPLE]):
            idx = np.clip(np.digitize(q, bins[1:-1]), 0, 9)
            xs = [q[idx == b].mean() for b in range(10) if (idx == b).sum() > 5]
            ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 5]
            ax[0].plot(xs, ys, "o-", ms=3, color=c, label=f"{k} (ECE {ece(y, q):.3f})")
        ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("observed frequency"); ax[0].legend(frameon=False)
        for c_, col in ((0, CLASS_COL[0]), (1, CLASS_COL[1])):
            ax[1].hist(p[y == c_], 30, alpha=.6, color=col, label=CLASS_NAME[c_])
        ax[1].set_xlabel("CIPHERNet score (full evidence)"); ax[1].set_ylabel("count"); ax[1].legend(frameon=False); ax[1].set_title("Score histograms")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F26_calibration_reliability", f26)

    def f27():
        from .metrics import aurc, risk_coverage
        y, P = _preds()
        fig, ax = plt.subplots(figsize=(4.4, 3))
        for (k, p), c in zip(P.items(), OI + [GREY, "#8B4513"]):
            cv, rk = risk_coverage(y, p)
            ax.plot(cv, rk, color=c, lw=1.1, label=f"{k} (AURC {aurc(y, p):.3f})")
        for a in (0.01, 0.02, 0.05):
            ax.axhline(a, color="k", ls=":", lw=.5)
        ax.set_xlabel("coverage"); ax.set_ylabel("selective risk"); ax.legend(frameon=False, fontsize=5.3); ax.set_ylim(0, .35)
        return fig
    attempt("F27_risk_coverage", f27)

    def f28():
        t = _load(root, "progressive_acquisition/policies.csv")
        t = t[t.budget.astype(str) == "inf"]
        ycol = "bayes_cost" if "bayes_cost" in t else "selective_risk"
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        fam = lambda p: (RED if p.startswith("static") else ORANGE if p.startswith("learned") else PURPLE if p.startswith("conformal")
                         else BLUE if p.startswith(("confidence", "entropy")) else GREY)
        ax.scatter(t.mean_cost, t[ycol], c=[fam(p) for p in t.policy], s=22, zorder=3)
        fr = t.sort_values("mean_cost")
        best, front = np.inf, []
        for _, r in fr.iterrows():
            if r[ycol] < best:
                front.append(r); best = r[ycol]
        f = pd.DataFrame(front)
        ax.step(f.mean_cost, f[ycol], where="post", color=GREEN, lw=1.2, label="Pareto front")
        for _, r in t.iterrows():
            ax.annotate(r.policy.replace("_", " ")[:30], (r.mean_cost, r[ycol]), fontsize=4.8, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("mean acquisition cost (normalised)"); ax.set_ylabel("expected decision cost" if ycol == "bayes_cost" else ycol)
        ax.legend(frameon=False); ax.set_title("Risk–cost trade-off of acquisition policies (C6, N6)")
        return fig
    attempt("F28_risk_cost_pareto", f28)

    def f29():
        t = _load(root, "progressive_acquisition/policies.csv")
        t = t[t.budget.astype(str) == "inf"].set_index("policy")
        cols = [c for c in ("freq_decode_payload", "freq_visual_model", "freq_context_ocr") if c in t]
        fig, ax = plt.subplots(1, 2, figsize=(7.6, 3), gridspec_kw={"width_ratios": [2.2, 1]})
        t[cols].rename(columns=lambda c: c.replace("freq_", "")).plot.barh(ax=ax[0], color=[GREEN, RED, PURPLE], width=0.8)
        ax[0].set_xlabel("fraction of scans acquiring the module"); ax[0].legend(frameon=False); ax[0].tick_params(axis="y", labelsize=5.5)
        s = A("selective")
        d = pd.Series(s["decisions_crc_001"]).value_counts()
        ax[1].pie(d.values, labels=[f"{k}\n{v}" for k, v in d.items()], colors=[{"ALLOW": GREEN, "BLOCK": RED, "ABSTAIN": ORANGE}[k] for k in d.index],
                  autopct="%1.0f%%", startangle=90, wedgeprops={"edgecolor": "white", "width": 0.5}, textprops={"fontsize": 6.5})
        ax[1].set_title("Decisions, CRC α = 1%")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F29_acquisition_frequency_and_decisions", f29)

    def f30():
        d = pd.read_parquet(root / "07_RESULTS/decoder_reliability/decoder_runs.parquet")
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for (k, g), c in zip(d.groupby("decoder"), OI):
            ax[0].hist(np.log10(g.latency_ms.clip(lower=0.01)), 40, alpha=.55, color=c, label=k)
        ax[0].set_xlabel("log10 latency (ms)"); ax[0].legend(frameon=False); ax[0].set_title("Decoder latency")
        c = _load(root, "computational_cost/latency_memory.csv")
        c = c[c.p50_ms.notna()]
        ax[1].barh(c.component, c.p50_ms, color=BLUE, label="p50")
        ax[1].barh(c.component, c.p95_ms - c.p50_ms, left=c.p50_ms, color=SKY, label="p95")
        ax[1].set_xlabel("ms per sample"); ax[1].legend(frameon=False); ax[1].set_title("Component latency")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F30_latency_distributions", f30)

    def f31():
        t = _load(root, "invariant_learning/ciml_variants.csv")
        fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.8), sharey=True)
        for a, col, lab, c in [(ax[0], "auc_full_mean", "full-evidence AUC", BLUE), (ax[1], "auc_visual_heldout_twins_mean", "visual AUC, held-out twins", RED),
                               (ax[2], "CIS_visual_heldout_mean", "visual CIS, held-out (↓)", ORANGE)]:
            err = t[col.replace("_mean", "_std")].fillna(0) if col.replace("_mean", "_std") in t else None
            a.barh(t.variant, t[col], xerr=err, color=c)
            a.set_xlabel(lab)
        ax[0].set_xlim(0.5, 1)
        return fig
    attempt("F31_ciml_variants", f31)

    def f31b():
        t = _load(root, "ablations/ablations.csv")
        t = t[t.test_auc.notna()]
        fig, ax = plt.subplots(figsize=(5.4, 0.22 * len(t) + 0.8))
        ax.barh(t.id + "  " + t.ablation.str[:38], t.test_auc, color=[RED if i == "A00" else BLUE for i in t.id])
        ax.set_xlim(max(0.4, t.test_auc.min() - 0.05), 1); ax.set_xlabel("test ROC-AUC"); ax.invert_yaxis(); ax.tick_params(axis="y", labelsize=6)
        ax.set_title("Ablation study (executed rows only)")
        return fig
    attempt("F31b_ablation_study", f31b)

    def f32():
        s = _load(root, "statistical_tests/statistics.json")
        ci = pd.DataFrame(s["auc_ci_grouped"]).T.sort_values("point")
        pb = pd.DataFrame(s["paired_bootstrap"]).T
        fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
        ax[0].errorbar(ci.point, range(len(ci)), xerr=[ci.point - ci.lo, ci.hi - ci.point], fmt="o", color=BLUE, ms=3, capsize=2)
        ax[0].set_yticks(range(len(ci)), ci.index); ax[0].set_xlabel("ROC-AUC, 95% grouped-bootstrap CI"); ax[0].axvline(.5, color="k", ls=":", lw=.6)
        holm = s.get("holm_adjusted_p", {})
        ax[1].errorbar(pb["diff"], range(len(pb)), xerr=[pb["diff"] - pb.lo, pb.hi - pb["diff"]], fmt="s", color=RED, ms=3, capsize=2)
        ax[1].set_yticks(range(len(pb)), [f"{k}\n(Holm p={holm.get(k, np.nan):.3g})" for k in pb.index], fontsize=6)
        ax[1].axvline(0, color="k", lw=.6); ax[1].set_xlabel("ΔAUC (paired, grouped)")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F32_statistical_effect_sizes", f32)

    def f33():
        p = _load(root, "prevalence/prevalence_scenarios.csv")
        q = p[p.target_fpr_dev == 0.01]
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for (m, g), c in zip(q.groupby("model"), OI):
            ax[0].semilogx(g.prevalence, g.ppv, "o-", c=c, label=m, ms=3)
            ax[1].loglog(g.prevalence, g.false_alerts_per_10k, "o-", c=c, ms=3, label=m)
        ax[0].set_xlabel("simulated prevalence"); ax[0].set_ylabel("PPV"); ax[0].legend(frameon=False)
        ax[1].set_xlabel("simulated prevalence"); ax[1].set_ylabel("false alerts / 10,000 scans")
        fig.suptitle("Prevalence-aware operating point (threshold chosen for 1% FPR on validation; achieved test FPR used)", fontsize=7.5)
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F33_prevalence", f33)

    def f34():
        imp = _load(root, "explainability/lexical_permutation_importance.csv").head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=BLUE)
        ax.set_xlabel("Δ ROC-AUC when permuted (test)"); ax.set_title("Lexical feature importance (LightGBM)")
        return fig
    attempt("F34_feature_importance", f34)

    def f35():
        ig = np.load(root / "07_RESULTS/explainability/integrated_gradients_visualcnn.npy")
        X = getattr(st, "X64", None)
        te = st.idx["test_internal"] if hasattr(st, "idx") else None
        if X is None or te is None:
            raise ValueError("needs in-memory inputs")
        fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.1))
        for k in range(5):
            ax[0, k].imshow(X[te[k], 0], cmap="gray"); ax[0, k].axis("off"); ax[0, k].set_title(CLASS_NAME[int(st.y[te[k]])], fontsize=7)
            ax[1, k].imshow(np.abs(ig[k, 0]), cmap="magma"); ax[1, k].axis("off")
        fig.suptitle("Integrated Gradients of the visual CNN (bottom): attribution concentrates on data/padding regions", fontsize=7.5)
        return fig
    attempt("F35_visual_explanations", f35)

    def f36():
        x = _load(root, "explainability/xai_summary.json")
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
        att = x["modality_attribution_mean"]
        ax[0].bar(list(att), list(att.values()), color=[RED, GREEN, PURPLE])
        ax[0].set_ylabel("mean |Δp| when removed"); ax[0].set_title("Modality attribution")
        f = x["deletion_faithfulness"]
        ax[1].plot(f["curve_attr"], "o-", color=BLUE, label="attribution order")
        ax[1].plot(f["curve_random"], "s--", color=GREY, label="random order")
        ax[1].set_xlabel("modalities removed"); ax[1].set_ylabel("mean confidence |p−0.5|"); ax[1].legend(frameon=False)
        ax[1].set_title("Deletion faithfulness (C16)")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F36_evidence_attribution", f36)

    def f37():
        v = A("visual_test")
        y, pv, pu, L = v["y"], v["p_vis"], v["p_url"], v["L"]
        err_v = (pv >= .5) != y
        err_u = (pu >= .5) != y
        fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.5))
        bins = np.linspace(np.log10(L.min()), np.log10(L.max()), 30)
        ax[0].hist(np.log10(L[~err_v]), bins, alpha=.6, color=GREEN, label="VisualCNN correct", density=True)
        ax[0].hist(np.log10(L[err_v]), bins, alpha=.6, color=RED, label="VisualCNN error", density=True)
        ax[0].set_xlabel("log10 payload length"); ax[0].legend(frameon=False); ax[0].set_title("Where the visual model fails")
        for c_ in (0, 1):
            ax[1].scatter(np.log10(L[y == c_]), pv[y == c_], s=3, alpha=.4, color=CLASS_COL[c_], label=CLASS_NAME[c_])
        ax[1].set_xlabel("log10 payload length"); ax[1].set_ylabel("visual score"); ax[1].legend(frameon=False); ax[1].set_title("Visual score tracks length")
        cats = pd.Series({"both correct": (~err_v & ~err_u).sum(), "visual only wrong": (err_v & ~err_u).sum(),
                          "URL only wrong": (~err_v & err_u).sum(), "both wrong": (err_v & err_u).sum()})
        ax[2].pie(cats.values, labels=[f"{k}\n{v}" for k, v in cats.items()], colors=[GREEN, RED, ORANGE, BLACK], autopct="%1.0f%%",
                  startangle=90, wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 6})
        ax[2].set_title("Failure taxonomy")
        for a, l in zip(ax, "abc"):
            _panel(a, l)
        return fig
    attempt("F37_failure_analysis", f37)

    def f38():
        c = _load(root, "computational_cost/latency_memory.csv")
        b = _load(root, "baselines/baseline_results.csv")
        b = b[b.get("predict_ms_per_sample").notna()] if "predict_ms_per_sample" in b else b.iloc[0:0]
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
        cc = c[c.throughput_per_s.notna()]
        ax[0].bar(cc.component, cc.throughput_per_s, color=BLUE); ax[0].set_ylabel("samples / s (batch 1)"); ax[0].set_yscale("log")
        plt.setp(ax[0].get_xticklabels(), rotation=20, ha="right"); ax[0].set_title("Throughput")
        for f_, g in b.groupby("features"):
            ax[1].scatter(g.predict_ms_per_sample, g.roc_auc, s=18, label=f_)
        ax[1].set_xscale("log"); ax[1].set_xlabel("inference ms / sample (batch)"); ax[1].set_ylabel("test ROC-AUC"); ax[1].legend(frameon=False, fontsize=6)
        ax[1].set_title("Cost vs performance (classical)")
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F38_F39_efficiency_and_size_vs_performance", f38)

    attempt("F40_contribution_summary", lambda: contribution_summary_fig(root))

    def f41():
        fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.6))
        drew = False
        for a, tag, t in [(ax[0], "twins_in_style", "in-style twins (C1)"), (ax[1], "twins_heldout_style", "held-out-style twins (C1)")]:
            try:
                z = A(tag)
                a.scatter(z["p_parent"], z["p_twin"], s=3, alpha=.4, c=[CLASS_COL[int(v)] for v in z["y"]])
                a.plot([0, 1], [0, 1], "k:", lw=.6); a.set_xlabel("score, original"); a.set_ylabel("score, twin"); a.set_title(t)
                drew = True
            except Exception:
                a.axis("off")
        p8 = root / "07_RESULTS/novelty_plugins/N8.json"
        if p8.exists():
            r = json.loads(p8.read_text(encoding="utf-8"))
            if "p_original" in r:
                ax[2].scatter(r["p_original"], r["p_swapped"], s=3, alpha=.4, c=[CLASS_COL[int(v)] for v in r["y"]])
                ax[2].plot([0, 1], [0, 1], "k:", lw=.6); ax[2].set_xlabel("score, original mask"); ax[2].set_title(f"mask-swap twins (N8), flip={r['flip_rate']:.2f}")
                drew = True
        if not drew:
            raise ValueError("no twin arrays")
        return fig
    attempt("F42_counterfactual_score_scatter", f41)

    def f43():
        v = A("visual_test")
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
        for a, k, t in [(ax[0], "p_vis", "VisualCNN"), (ax[1], "p_url", "URL char-TF-IDF")]:
            for c_ in (0, 1):
                a.hist(v[k][v["y"] == c_], 30, alpha=.6, color=CLASS_COL[c_], label=CLASS_NAME[c_])
            a.set_xlabel(f"{t} score"); a.set_ylabel("count"); a.legend(frameon=False)
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F43_score_histograms", f43)

    def f44():
        d = A("data")
        pt = pd.Series(d["ptype"]).value_counts()
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
        ax[0].pie(pt.values, labels=[f"{k}\n{v:,}" for k, v in pt.items()], colors=OI[:len(pt)], autopct="%1.1f%%", startangle=90,
                  wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 6.5})
        ax[0].set_title("Decoded payload types (N4 routing)")
        cb = _load(root, "counterfactual/cfqrbench_stats.csv")
        piv = cb.pivot_table(index="z_error", columns="z_generator", values="n", aggfunc="sum")
        piv.plot.bar(ax=ax[1], rot=0, color=[BLUE, ORANGE])
        ax[1].set_ylabel("twins"); ax[1].set_xlabel("ECC level"); ax[1].set_title("CF-QRBench factorial coverage"); ax[1].legend(frameon=False)
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F44_payload_types_and_cfbench_design", f44)

    def f45():
        per = _load(root, "large_scale/per_seed.csv")
        summ = _load(root, "large_scale/summary.csv")
        sets = list(dict.fromkeys(per.test_set))
        fig, ax = plt.subplots(1, 2, figsize=(7.8, 3), gridspec_kw={"width_ratios": [1.6, 1]})
        for j, (ev, c) in enumerate((("full", BLUE), ("visual", RED))):
            data = [per[(per.test_set == k) & (per.evidence == ev)].auc.values for k in sets]
            pos = np.arange(len(sets)) + (j - 0.5) * 0.35
            bp = ax[0].boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set(facecolor=_tint(c, 0.4), edgecolor=c)
            for m_ in bp["medians"]:
                m_.set(color="black")
            for k_, d_ in enumerate(data):
                ax[0].scatter(np.full(len(d_), pos[k_]), d_, s=6, color=c, zorder=3)
            ax[0].plot([], [], color=c, label=f"{ev} evidence")
        ax[0].set_xticks(range(len(sets)), [k.replace(":", "\n")[:28] for k in sets], fontsize=6, rotation=15)
        ax[0].set_ylabel("ROC-AUC per seed"); ax[0].legend(frameon=False, loc="lower left", fontsize=6.5); ax[0].set_title(f"Seed distributions (n = {per.seed.nunique()} seeds)")
        f = summ[summ.evidence == "full"]
        ax[1].errorbar(f.ensemble_auc, range(len(f)), xerr=[f.ensemble_auc - f.ensemble_auc_lo, f.ensemble_auc_hi - f.ensemble_auc], fmt="o", color=BLUE, capsize=2, label="seed ensemble")
        if "url_only_auc" in f:
            ax[1].scatter(f.url_only_auc, range(len(f)), marker="D", color=GREEN, s=14, label="URL-only reference", zorder=3)
        ax[1].set_yticks(range(len(f)), [k[:24] for k in f.test_set], fontsize=6); ax[1].set_xlabel("ROC-AUC (95% grouped bootstrap)")
        ax[1].legend(frameon=False, fontsize=6, loc="best"); ax[1].set_title("Ensemble per test set"); ax[1].set_ylim(-0.6, len(f) - 0.4)
        _panel(ax[0], "a"); _panel(ax[1], "b")
        return fig
    attempt("F45_large_scale_seed_distributions", f45)

    def f46():
        c = _load(root, "large_scale/calibration_shift.csv")
        c = c[c.evidence == "full"]
        x = np.arange(len(c))
        fig, ax = plt.subplots(figsize=(6, 2.8))
        sel = "ece_selected_mean" in c.columns and c.ece_selected_mean.notna().any()
        w = 0.27 if sel else 0.4
        ax.bar(x - w if sel else x - 0.2, c.ece_raw_mean, w, yerr=c.ece_raw_sd, color=RED, label="raw")
        ax.bar(x if sel else x + 0.2, c.ece_temperature_mean, w, yerr=c.ece_temperature_sd, color=BLUE, label="temperature (NLL, calibration split)")
        if sel:
            ax.bar(x + w, c.ece_selected_mean, w, yerr=c.ece_selected_sd, color=GREEN, label="selected (cross-fitted ECE, calibration split)")
        ax.set_xticks(x, [k[:24] for k in c.test_set], rotation=15, fontsize=6.5); ax.set_ylabel("ECE (mean ± sd over seeds)")
        ax.legend(frameon=False, fontsize=6.5); ax.set_title("Calibration under corpus / style / generator shift")
        return fig
    attempt("F46_large_scale_calibration_shift", f46)

    def f47():
        man = _load(root, "large_scale/corpus_manifest.json")
        fig, ax = _canvas(7.4, 3.4)
        ax.text(0.5, 0.96, "Track B data plan: development, external validation and frozen external tests" + ("  [SANDBOX HARNESS]" if man.get("harness") else ""),
                ha="center", fontsize=9, fontweight="bold")
        _box(ax, 0.01, 0.42, 0.2, 0.3, "Development corpus\n" + "\n".join(__import__("textwrap").wrap(man['plan']['dev'], 26)[:3]) + f"\n{man['n_dev']:,} URLs", fc=_tint(BLUE), ec=BLUE, fs=6.5)
        sp = man.get("splits", {})
        for i, k in enumerate(("train", "validation", "calibration", "test_internal")):
            _box(ax, 0.27, 0.78 - i * 0.18, 0.17, 0.13, f"{k}\n{sp.get(k, 0):,}", fc=_tint([BLUE, ORANGE, GREEN, RED][i]), ec=[BLUE, ORANGE, GREEN, RED][i], fs=6.5)
            _arrow(ax, (0.21, 0.57), (0.27, 0.845 - i * 0.18))
        _box(ax, 0.50, 0.62, 0.2, 0.25, f"Label-independent QR rendering\n(parallel, uint8 memmap)\n+ invariance pairs\n{len(man['seeds'])} seeds × CIPHERNet",
             fc=_tint(PURPLE), ec=PURPLE, fs=6.3)
        _arrow(ax, (0.44, 0.845), (0.50, 0.75))
        _box(ax, 0.50, 0.28, 0.2, 0.2, "Temperature + CRC\nper seed (calibration split)\n→ seed ensemble", fc=_tint(GREEN), ec=GREEN, fs=6.3)
        _arrow(ax, (0.44, 0.305), (0.50, 0.38)); _arrow(ax, (0.60, 0.62), (0.60, 0.48))
        roles = [(k, v["role"], v["n"]) for k, v in man["sets"].items() if k != "internal_test"]
        for i, (k, role, n) in enumerate(roles[:5]):
            c = ORANGE if role == "external_validation" else RED
            _box(ax, 0.76, 0.80 - i * 0.17, 0.23, 0.13, f"{role.replace('_', ' ')}\n{k[:30]}\n{n:,}", fc=_tint(c), ec=c, fs=5.8)
            _arrow(ax, (0.70, 0.38), (0.76, 0.865 - i * 0.17), lw=0.7)
        _box(ax, 0.01, 0.05, 0.69, 0.13, "Exact-URL and shared-domain overlap removed from every external set\n"
             "grouped splits frozen (SHA-256) · external sets never used for training or thresholds", fc=_tint(GREY, 0.12), ec=GREY, fs=6.2)
        return fig
    attempt("F47_large_scale_data_plan", f47)

    def f48():
        per = _load(root, "large_scale/per_seed.csv")
        nl = _load(root, "large_scale/novel_logic.json")
        a = nl["alpha"]
        fig, ax = plt.subplots(1, 4, figsize=(11, 3), gridspec_kw={"wspace": 0.55})
        it = per[per.test_set == "internal_test"]
        for j, (ev, mk) in enumerate((("full", "o"), ("visual", "s"))):
            q = it[it.evidence == ev]
            ax[0].scatter(np.full(len(q), j - 0.12), q.crc_fn_among_allowed, color=RED, marker=mk, s=16, label="CRC" if j == 0 else None)
            ql = q.ltt_fn_among_allowed.dropna()
            ax[0].scatter(np.full(len(ql), j + 0.12), ql, color=BLUE, marker=mk, s=16, label="LTT (N11)" if j == 0 else None)
            if len(ql) < len(q):
                ax[0].text(j + 0.3, 0.6, f"LTT: no code\nallowed in\n{len(q) - len(ql)} seed(s)", transform=ax[0].get_xaxis_transform(),
                           ha="center", fontsize=5.5, color=BLUE)
        ax[0].axhline(a, ls="--", color="k", lw=0.8); ax[0].set_xticks([0, 1], ["full", "image only"])
        ax[0].set_ylabel("P(phishing | ALLOW)"); ax[0].set_title("N11 conditional risk", fontsize=8); ax[0].legend(frameon=False, fontsize=6)
        v = [nl["N12_visual_shared_missed_per_scan"], nl["N12_visual_state_missed_per_scan"]]
        fb = [nl["N12_visual_shared_false_block_per_scan"], nl["N12_visual_state_false_block_per_scan"]]
        x = np.arange(2)
        ax[1].bar(x - 0.2, v, 0.4, color=RED, label="missed / scan"); ax[1].bar(x + 0.2, fb, 0.4, color=ORANGE, label="false block / scan")
        ax[1].axhline(a, ls="--", color="k", lw=0.8); ax[1].set_xticks(x, ["shared\nengine", "state-\nconditional"])
        ax[1].set_ylabel("rate per scan"); ax[1].set_title("N12 image-only decisions", fontsize=8); ax[1].legend(frameon=False, fontsize=5.5, loc="upper right")
        ax[1].set_ylim(0, max(v + fb + [a]) * 1.5)
        if nl.get("N13_shifted_missed_per_scan_ungated") == nl.get("N13_shifted_missed_per_scan_ungated"):
            e = [nl["N13_shifted_cost_ungated"], nl["N13_shifted_cost_gated"]]
            ax[2].bar([0, 1], e, color=[RED, GREEN])
            ax[2].set_ylim(0, max(e) * 1.45)
            ax[2].set_xticks([0, 1], ["no gate", "shift gate"])
            ax[2].text(0.5, 0.97, f"OOD gate in/shift: {nl['N13_gate_rate_internal']:.3f}/{nl['N13_gate_rate_shifted']:.3f}\n"
                       f"score alarm in/shift: {nl.get('N13_alarm_rate_internal', 0):.3f}/{nl.get('N13_alarm_rate_shifted', 0):.3f}",
                       ha="center", va="top", fontsize=6, transform=ax[2].transAxes)
        ax[2].set_ylabel("decision cost / scan (shifted)"); ax[2].set_title("N13 two-level shift gate", fontsize=8)
        ax[3].bar([0, 1], [abs(nl["N14_corr_minimal"]), abs(nl["N14_corr_padded"])], color=[RED, BLUE])
        ax[3].set_xticks([0, 1], ["minimal\nversion", f"padded\n(V={nl['N14_pad_version']})"]); ax[3].set_ylabel("|corr(version, label)|")
        ax[3].set_title(f"N14 AUC {nl['N14_internal_full_auc_minimal']:.3f}→{nl['N14_internal_full_auc_padded']:.3f}", fontsize=8)
        for i_, l_ in enumerate("abcd"):
            _panel(ax[i_], l_)
        return fig
    attempt("F48_novel_logic_N11_N14", f48)
    return made


def make_tables(st) -> dict:
    from .tables import make_all_tables
    return make_all_tables(st)
