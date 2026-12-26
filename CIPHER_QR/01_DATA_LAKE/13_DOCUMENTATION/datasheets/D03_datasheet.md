# Datasheet — D03 Trad & Chehab Quishing Dataset
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: development corpus for the visual shortcut audit (decodable offline)
- Citation: Trad F., Chehab A., Detecting Quishing Attacks with Machine Learning Techniques Through QR Code Analysis. In: Artificial Intelligence Applications and Innovations (AIAI 2026), IFIP Advances in Information and Communication Technology, Springer, Cham, 2026, pp. 194-206, doi:10.1007/978-3-032-30805-4_14 (preprint: arXiv:2505.03451)

## Composition
- Modalities: qr_matrix; real or synthetic: synthetic renders of real PhishStorm URLs
- records: 9,987 (phishing 4,982, benign 5,005, other/unknown 0)
- payload length: median 42, p95 194
- collection dates: NaT → NaT
- distinct registrable domains: 6,084
- Label mapping applied: `{0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis; acquisition method: `git`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0 (repository LICENSE); DOI: 10.1007/978-3-032-30805-4_14; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
