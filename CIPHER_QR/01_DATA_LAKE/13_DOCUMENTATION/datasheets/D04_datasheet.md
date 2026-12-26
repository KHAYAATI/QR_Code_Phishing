# Datasheet — D04 PhishVN QR study
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: external decoder-robustness reference (C3); benchmark URLs are hashed
- Citation: Nguyen Vu T., PhishVN QR study: decoder benchmark, restoration and prevalence data, Zenodo v1.1.0 (2026), doi:10.5281/zenodo.24055077

## Composition
- Modalities: decoder_tables; real or synthetic: synthetic sweep (images not included) + real prevalence logs
- not acquired in this run
- Label mapping applied: `{}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://zenodo.org/records/24055077; acquisition method: `withdrawn`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0; DOI: 10.5281/zenodo.24055077; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
