# Datasheet — D13 Web page phishing detection (Hannousse & Yahiouche)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: small, peer-reviewed external test (zero-shot)
- Citation: Hannousse A., Yahiouche S., Towards benchmark datasets for machine learning based website phishing detection: an experimental study, Eng. Appl. Artif. Intell. 104 (2021) 104347; arXiv:2010.12847

## Composition
- Modalities: url, url_features; real or synthetic: real
- records: 11,429 (phishing 5,715, benign 5,714, other/unknown 0)
- payload length: median 47, p95 132
- collection dates: NaT → NaT
- distinct registrable domains: 6,633
- Label mapping applied: `{'phishing': 1, 'legitimate': 0}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://huggingface.co/datasets/pirocheto/phishing-url; acquisition method: `huggingface`
- Notes: 11,430 balanced URLs (7.7k train / 3.8k test)

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0 (Hugging Face mirror); DOI: 10.1016/j.engappai.2021.104347; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
