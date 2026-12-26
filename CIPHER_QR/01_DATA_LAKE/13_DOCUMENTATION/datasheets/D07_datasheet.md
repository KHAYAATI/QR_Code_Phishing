# Datasheet — D07 PhishTank archived snapshots
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: withdrawn in v1.6 (was: optional temporal positives)
- Citation: PhishTank, Cisco Talos Intelligence Group

## Composition
- Modalities: url, submission_time; real or synthetic: real
- not acquired in this run
- Label mapping applied: `{}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://phishtank.org/; acquisition method: `withdrawn`
- Notes: —

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: PhishTank terms of use (API key required for feed); DOI: —; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
