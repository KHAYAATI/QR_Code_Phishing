# Datasheet — D06 PhiUSIIL Phishing URL
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: supplementary URL baselines (after overlap audit)
- Citation: Prasad A., Chandra S., PhiUSIIL: A diverse security profile empowered phishing URL detection framework..., Computers & Security 136 (2024) 103545, doi:10.1016/j.cose.2023.103545

## Composition
- Modalities: url, url_features; real or synthetic: real
- records: 235,732 (phishing 100,911, benign 134,821, other/unknown 0)
- payload length: median 28, p95 74
- collection dates: NaT → NaT
- distinct registrable domains: 175,456
- Label mapping applied: `{1: 0, 0: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset; acquisition method: `http`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0; DOI: 10.1016/j.cose.2023.103545; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
