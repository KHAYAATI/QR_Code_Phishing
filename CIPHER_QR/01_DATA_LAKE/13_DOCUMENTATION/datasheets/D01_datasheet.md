# Datasheet — D01 CIC-Trap4Phish 2025
*(Gebru et al., Datasheets for Datasets, CACM 2021; answered from the verified registry and measured statistics.)*

## Motivation
- Role in CIPHER-QR: attachment-feature tables: N21 provenance-shortcut audit only (the tables hold no QR image and no URL)
- Citation: Nejati F. et al., CIC-Trap4Phish: A Unified Multi-Format Dataset for Phishing and Quishing Attachment Detection, arXiv:2602.09015 (2026) [preprint]

## Composition
- Modalities: qr_image, url, doc_features; real or synthetic: QR images generated from URL lists; Excel subset: benign files generated (see N21)
- not acquired in this run
- Label mapping applied: `{'benign': 0, 'malicious': 1, 'phishing': 1, 'legitimate': 0}` (other values → 4 = unknown, quarantined from training)

## Collection process
- Official source: https://www.unb.ca/cic/datasets/trap4phish2025.html; acquisition method: `local`
- Notes: v1.6: the UNB page needs a form, so the notebook FINDS the feature tables you downloaded (Excel_All_Features.csv, and Word/PDF/HTML_All_Features.csv if present) in DATA_INBOX, next to the notebook or in Downloads, and copies them here. The QR and document subsets are NOT paired.

## Preprocessing
- Canonicalisation, registrable domain (bundled PSL), payload typing; SHA-256 of payload and canonical URL;
  exact-duplicate resolution; connected-component grouped splits (payload, canonical URL, domain key).

## Uses and limits
- Payloads are inert strings and are never resolved. Labels are the publisher's; conflicts across corpora are audited (N18).

## Distribution and licence
- Licence: UNKNOWN (not stated on page); DOI: —; files and SHA-256 in `00_REGISTRY/data_sources.csv`.

## Maintenance
- Re-acquisition is pinned (Hugging Face revision sha / Zenodo record version / git commit) in the provenance log.
