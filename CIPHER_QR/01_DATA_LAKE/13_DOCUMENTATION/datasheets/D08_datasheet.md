# Datasheet — D08 B-PhishQR artifacts
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: related-work comparison of cryptographic verification (NOT a labelled classification dataset)
- Citation: Yalda R., Khan A., Nepal N., B-PhishQR, Telematics and Informatics Reports 21 (2026) 100289, doi:10.1016/j.teler.2025.100289

## Composition
- Modalities: code_only; real or synthetic: n/a
- not acquired in this run
- Label mapping applied: `{}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://github.com/Rouwa/QRCodeApplication; acquisition method: `withdrawn`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: UNKNOWN; DOI: 10.1016/j.teler.2025.100289; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
