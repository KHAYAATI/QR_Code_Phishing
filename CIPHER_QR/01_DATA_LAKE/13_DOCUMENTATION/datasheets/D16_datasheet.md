# Datasheet — D16 Multi-version Benign & Malicious QR codes (Kaggle, samahsadiq)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: public real-QR set with the same URLs at several versions: E36 version probe and transfer test (supplementary)
- Citation: samahsadiq (Kaggle), Multi-version Benign & Malicious QR codes dataset, Kaggle, https://www.kaggle.com/datasets/samahsadiq/multiversion-benign-malicious-qr-codes-dataset (accessed 2026-12-17)

## Composition
- Modalities: qr_image; real or synthetic: real URLs; QR images rendered by the publisher at chosen versions
- records: 700 (phishing 350, benign 350, other/unknown 0)
- payload length: median 49, p95 49
- collection dates: NaT → NaT
- distinct registrable domains: 60
- Label mapping applied: `{0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://www.kaggle.com/datasets/samahsadiq/multiversion-benign-malicious-qr-codes-dataset; acquisition method: `local`
- Notes: Kaggle needs an account and the notebook never asks for credentials: it finds the folder (version_N/benign, version_N/malicious) in DATA_INBOX or inside an archive put there

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: UNKNOWN (not stated on the Kaggle page, checked 2026-12-17); DOI: —; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
