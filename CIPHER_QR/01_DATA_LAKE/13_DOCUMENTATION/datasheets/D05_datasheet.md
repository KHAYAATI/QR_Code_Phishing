# Datasheet — D05 PhishVN URL dataset
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: geographic + temporal external URL test; gold/silver tiers preserved
- Citation: Nguyen Vu T., PhishVN: A Time-Stamped Vietnamese URL Phishing Dataset with Impersonation-Scenario Labels and Confidence Tiers, Zenodo (2026), doi:10.5281/zenodo.22849019

## Composition
- Modalities: url, timestamp, confidence_tier; real or synthetic: real
- records: 53,078 (phishing 36,697, benign 16,381, other/unknown 0)
- payload length: median 15, p95 31
- collection dates: 2020-02-08 00:00:00+00:00 → 2026-03-25 00:00:00+00:00
- distinct registrable domains: 28,641
- Label mapping applied: `{'phishing': 1, 'phish': 1, 'malicious': 1, 'scam': 1, 'fraud': 1, 'legitimate': 0, 'legit': 0, 'benign': 0, 'safe': 0, 'clean': 0, 1: 1, 0: 0}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://zenodo.org/records/22849019; acquisition method: `zenodo`
- Notes: Open tier also on Mendeley Data doi:10.17632/b97hxbxtpd.5. v1.9: the Zenodo record holds no URL table (no D05 row was usable in the GPU run of 2026-12-16); the open-tier package PhishVN_v3.1.1_open.zip (CC BY 4.0, 53,116 URLs) is used together with it when you put it in DATA_INBOX (data/dataset_url.csv, the full record table)

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: CC BY 4.0; DOI: 10.5281/zenodo.22849019; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
