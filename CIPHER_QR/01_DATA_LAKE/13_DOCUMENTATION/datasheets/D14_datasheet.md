# Datasheet — D14 Ebbu2017 phishing URL dataset (Sahingoz et al.)
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: external test (zero-shot); development fallback where Hugging Face and UCI are unreachable; N19 example: legitimate URLs carry a scheme, phishing URLs mostly do not (formatting shortcut)
- Citation: Sahingoz O.K., Buber E., Demir O., Diri B., Machine learning based phishing detection from URLs, Expert Systems with Applications 117 (2019) 345-357

## Composition
- Modalities: url; real or synthetic: real
- records: 73,565 (phishing 37,175, benign 36,390, other/unknown 0)
- payload length: median 56, p95 152
- collection dates: NaT → NaT
- distinct registrable domains: 21,600
- Label mapping applied: `{0: 0, 1: 1}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://github.com/ebubekirbbr/pdd; acquisition method: `github_raw`
- Notes: 73,575 URLs (36,400 legitimate / 37,175 phishing), JSON lists; pinned commit; GitHub only (no HF/UCI needed)

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: public GitHub repository (no licence file; research use, cite the paper); DOI: 10.1016/j.eswa.2018.09.029; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
