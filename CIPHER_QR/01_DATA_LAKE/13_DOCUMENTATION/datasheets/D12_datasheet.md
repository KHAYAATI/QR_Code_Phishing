# Datasheet — D12 Federated Phishing URLs (flwrlabs)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: external validation (cross-source, large); labels 1 = phishing/malicious, 0 = benign
- Citation: Flower Labs, Federated Phishing URLs (derived from ealvaradob/phishing-dataset urls.json and kmack/Phishing_urls), Hugging Face dataset (2026)

## Composition
- Modalities: url; real or synthetic: real (aggregated public URL lists)
- records: 113,200 (phishing 56,855, benign 56,345, other/unknown 0)
- payload length: median 34, p95 109
- collection dates: NaT → NaT
- distinct registrable domains: 66,271
- Label mapping applied: `{0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://huggingface.co/datasets/flwrlabs/fed-phishing-urls; acquisition method: `huggingface`
- Notes: 1.13 M URLs (1,019,074 train / 113,232 test), url/label/client_id

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: Apache-2.0 (dataset card); DOI: —; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
