# Datasheet — D15 1000 Images of Malicious and Benign QR codes 2025 (Galadima)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: public real-QR image set: E36 shortcut audit and transfer test of the Track B detector (supplementary)
- Citation: Galadima S., Dataset of 1000 Images of Malicious and Benign QR codes 2025, Mendeley Data, V1 (2025), doi:10.17632/cmhh7744sp.1

## Composition
- Modalities: qr_image; real or synthetic: real URLs; QR images rendered by the publisher
- records: 1,000 (phishing 500, benign 500, other/unknown 0)
- payload length: median 29, p95 63
- collection dates: NaT → NaT
- distinct registrable domains: 714
- Label mapping applied: `{0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://data.mendeley.com/datasets/cmhh7744sp/1; acquisition method: `local`
- Notes: Mendeley's 'Download all' needs a browser: the notebook finds the folder (benign_qr_images_500 / malicious_qr_images_500) in DATA_INBOX or inside an archive put there

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0; DOI: 10.17632/cmhh7744sp.1; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
