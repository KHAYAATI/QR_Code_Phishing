# CIPHER-QR research protocol (pre-specified before final testing)

## Primary endpoints (fixed in advance)
1. **E-P1 (shortcut):** test ROC-AUC of visual models on the *exact-length-matched* internal test subset vs. unmatched.
2. **E-P2 (invariance):** relative Counterfactual Instability Score (CIS_rel) of the visual risk branch on held-out rendering styles, at equal or better test AUC.
3. **E-P3 (risk–cost):** expected decision cost (c_FN=10, c_FP=1, c_abstain=0.3) vs. mean acquisition cost, against static full fusion.
4. **E-P4 (selective safety):** per-scan missed-phishing rate among ALLOW decisions at α ∈ {0.5%, 1%, 2%, 5%}.
Secondary endpoints: every other metric in §27 of the master prompt. Multiple comparisons: Holm. Resampling unit: leakage group.

## Research questions and falsifiable hypotheses
| RQ | Hypothesis (H) | Rejected if |
|---|---|---|
| RQ1 shortcuts | H1: visual AUC on length-matched data is ≥0.05 lower than unmatched | ΔAUC < 0.05 or CI includes 0 |
| RQ2 residual performance | H2: after controlling length, version, generator, provenance, visual AUC ≤ 0.65 | visual AUC > 0.65 on matched + generator-disjoint test |
| RQ3 invariance | H3: CIML lowers held-out-style CIS_rel vs. standard & augmentation (seed-averaged) | not lower, or AUC drops > 0.02 |
| RQ4 decoder reliability | H4: learned reliability has lower ECE than raw agreement | ECE not lower |
| RQ5 contradiction reasoning | H5: relational GAT > concatenation fusion (paired grouped bootstrap) | CI of ΔAUC includes 0 |
| RQ6 progressive acquisition | H6: a policy reaches ≤ static Bayes cost with ≥20% lower acquisition cost | no such policy |
| RQ7 selective prediction | H7: CRC keeps missed-phishing ≤ α on exchangeable internal test | violation on internal test |
| RQ8 distribution shift | H8: performance drop on external/temporal/geographic corpora is measurable and reported | (descriptive) |
| RQ9 insufficient evidence | H9: uncertainty components rank errors above chance (AUC > 0.5) | AUC ≤ 0.5 |
| RQ10 prevalence | H10: at 0.1% prevalence PPV < 0.5 for all models at 1% FPR | (descriptive; quantifies base-rate) |
| RQ11 visual increment | H11: payload+visual stacking improves over payload-only | CI of ΔAUC includes 0 |
| RQ12 lightweight | H12: a distilled student stays within 0.02 AUC at < 1 ms/sample on CPU | gap > 0.02 |

## Threat model
In scope: QR codes in e-mail bodies, PDF/Office attachments, images, printed material photographed by a phone; damaged/partially
unreadable codes; unknown generators/styles; misleading context; missing or contradictory evidence; unseen domains; non-URL payloads.
Labels: phishing · benign · other-malicious · unsupported payload · unknown/insufficient evidence. Non-URL payloads are routed
(N4), never auto-labelled phishing; undecodable codes are never auto-labelled malicious or benign.
Out of scope: adversarial optimisation against deployed products; live crawling; credential collection.
Safety: payloads are inert strings, never resolved; no downloaded HTML/JS/macros executed; untrusted pickles loaded with a
numpy-only unpickler; synthetic examples use reserved non-resolving domains (example.invalid / example.com).

## Data roles
D03 Trad & Chehab = development corpus (grouped 65/15/10/10). D01/D02/D05/D06 = frozen external tests (zero-shot), overlap removed
against D03. External validation (if used) only for documented model selection; final external test untouched until freeze.
