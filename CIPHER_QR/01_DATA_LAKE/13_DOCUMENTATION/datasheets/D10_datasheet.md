# Datasheet — D10 Quishing awareness survey (Binus)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: context only (human factors); not used for detector training
- Citation: Syamsuar D., Dataset of Analysis of QR Code Phishing (Quishing) Awareness..., Zenodo (2026), doi:10.5281/zenodo.23854556

## Composition
- Modalities: survey; real or synthetic: real
- not acquired in this run
- Label mapping applied: `{}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://zenodo.org/records/23854556; acquisition method: `withdrawn`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: UNKNOWN (check record); DOI: 10.5281/zenodo.23854556; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
