# Datasheet — D09 ADAPT-PHISH artifacts
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: prior work of the authors (cited); no data are taken from it
- Citation: Khayati M., Bourigue R., Ait Omar D., Baslam M., ADAPT-PHISH: Leakage-Audited Cross-Corpus Evaluation of Phishing URL Detectors and a Negative Result on Evidence-Gated Adaptation. IEEE Access 14 (2026) 183806-183841, doi:10.1109/ACCESS.2026.3756543

## Composition
- Modalities: url; real or synthetic: real
- not acquired in this run
- Label mapping applied: `{}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://doi.org/10.1109/ACCESS.2026.3756543; acquisition method: `withdrawn`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: UNKNOWN; DOI: 10.1109/ACCESS.2026.3756543; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
