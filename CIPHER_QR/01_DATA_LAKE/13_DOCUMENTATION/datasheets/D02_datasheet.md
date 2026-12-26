# Datasheet — D02 PhreshPhish
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: URL-branch training + temporal external test (original train/test split preserved)
- Citation: Dalton T. et al., PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark, arXiv:2507.10854 (2025) [preprint]

## Composition
- Modalities: url, html, date, lang; real or synthetic: real
- records: 666,284 (phishing 298,301, benign 367,983, other/unknown 0)
- payload length: median 48, p95 114
- collection dates: 2024-07-02 00:00:00+00:00 → 2025-12-16 00:00:00+00:00
- distinct registrable domains: 186,652
- Label mapping applied: `{'benign': 0, 'phish': 1, 'phishing': 1, 0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://huggingface.co/datasets/phreshphish/phreshphish; acquisition method: `huggingface`
- Notes: ~37 GB parquet with HTML. Only the listed columns are streamed; HTML is skipped. The official base-rate benchmark lists (benchmark/*.txt, sha256 ids, ~3 MB) are downloaded for N15.

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0 (dataset card); DOI: —; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
