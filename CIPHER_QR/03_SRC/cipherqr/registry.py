"""Verified dataset registry (D01–D16; D12/D13 added in v1.4 and checked on the Hub on 2026-12-14; D14 added in v1.5,
files checked on GitHub at the pinned commit on 2026-12-15; D15/D16 added in v1.9, records checked on 2026-12-17).

Metadata below was checked against the official pages on 2026-12-13. Fields that the
publisher does not state are recorded as "UNKNOWN" — never guessed.
`acquire` describes the authorised, unauthenticated download method; nothing here
bypasses forms, gating or authentication.
"""
from __future__ import annotations

import json
from pathlib import Path

DATASETS = [
    {
        "dataset_id": "D01", "name": "CIC-Trap4Phish 2025", "lake_dir": "CIC_TRAP4PHISH",
        "official_url": "https://www.unb.ca/cic/datasets/trap4phish2025.html",
        "citation": "Nejati F. et al., CIC-Trap4Phish: A Unified Multi-Format Dataset for Phishing and Quishing "
                    "Attachment Detection, arXiv:2602.09015 (2026) [preprint]",
        "license": "UNKNOWN (not stated on page)", "doi": "", "peer_reviewed": False,
        "usage_terms": "page re-checked 2026-12-16: no licence or terms stated (footer: (c) University of New Brunswick)",
        "modalities": ["qr_image", "url", "doc_features"], "real_or_synthetic": "QR images generated from URL lists; Excel subset: benign files generated (see N21)",
        "acquire": {"method": "local", "url": "https://www.unb.ca/cic/datasets/trap4phish2025.html",
                    "note": "v1.6: the UNB page needs a form, so the notebook FINDS the feature tables you downloaded "
                            "(Excel_All_Features.csv, and Word/PDF/HTML_All_Features.csv if present) in DATA_INBOX, next to "
                            "the notebook or in Downloads, and copies them here. The QR and document subsets are NOT paired."},
        "role": "attachment-feature tables: N21 provenance-shortcut audit only (the tables hold no QR image and no URL)",
        "known_sha256": {"Excel_All_Features.csv": "c7bc6d70050dd9d622ef158a3c6db868bc881b4a124726c7e90bcf5d64dbb867"},
        "label_map": {"benign": 0, "malicious": 1, "phishing": 1, "legitimate": 0},
    },
    {
        "dataset_id": "D02", "name": "PhreshPhish", "lake_dir": "PHRESHPHISH",
        "official_url": "https://huggingface.co/datasets/phreshphish/phreshphish",
        "citation": "Dalton T. et al., PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website "
                    "Dataset and Benchmark, arXiv:2507.10854 (2025) [preprint]",
        "license": "CC BY 4.0 (dataset card)", "doi": "", "peer_reviewed": False,
        "usage_terms": "dataset card (checked 2026-12-16): 'should only be used for anti-phishing research' -- "
                       "a publisher request stated next to the licence, not a CC BY 4.0 condition; honoured here",
        "modalities": ["url", "html", "date", "lang"], "real_or_synthetic": "real",
        "acquire": {"method": "huggingface", "repo_id": "phreshphish/phreshphish", "revision": "main",
                    "columns": ["sha256", "url", "label", "target", "date", "lang"], "benchmarks": "benchmark/**",
                    "note": "~37 GB parquet with HTML. Only the listed columns are streamed; HTML is skipped. The official "
                            "base-rate benchmark lists (benchmark/*.txt, sha256 ids, ~3 MB) are downloaded for N15."},
        "role": "URL-branch training + temporal external test (original train/test split preserved)",
        "label_map": {"benign": 0, "phish": 1, "phishing": 1, 0: 0, 1: 1},
    },
    {
        "dataset_id": "D03", "name": "Trad & Chehab Quishing Dataset", "lake_dir": "TRAD_CHEHAB",
        "official_url": "https://github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis",
        "citation": "Trad F., Chehab A., Detecting Quishing Attacks with Machine Learning Techniques Through QR "
                    "Code Analysis. In: Artificial Intelligence Applications and Innovations (AIAI 2026), IFIP Advances in "
                    "Information and Communication Technology, Springer, Cham, 2026, pp. 194-206, "
                    "doi:10.1007/978-3-032-30805-4_14 (preprint: arXiv:2505.03451)",
        "license": "CC BY 4.0 (repository LICENSE)", "doi": "10.1007/978-3-032-30805-4_14", "peer_reviewed": True,
        "modalities": ["qr_matrix"], "real_or_synthetic": "synthetic renders of real PhishStorm URLs",
        "acquire": {"method": "git", "url": "https://github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis",
                    "files": ["QuishingDataset.zip"]},
        "role": "development corpus for the visual shortcut audit (decodable offline)",
        "label_map": {0: 0, 1: 1},
    },
    {
        "dataset_id": "D04", "name": "PhishVN QR study", "lake_dir": "PHISHVN_QR",
        "official_url": "https://zenodo.org/records/24055077",
        "citation": "Nguyen Vu T., PhishVN QR study: decoder benchmark, restoration and prevalence data, "
                    "Zenodo v1.1.0 (2026), doi:10.5281/zenodo.24055077",
        "license": "CC BY 4.0", "doi": "10.5281/zenodo.24055077", "zenodo_record": "24055077",
        "peer_reviewed": False, "modalities": ["decoder_tables"], "real_or_synthetic": "synthetic sweep (images not included) + real prevalence logs",
        "acquire": {"method": "withdrawn", "record": "24055077",
                    "reason": "not used by any experiment (decoder robustness is measured on D03 and CF-QRBench); cited only"},
        "role": "external decoder-robustness reference (C3); benchmark URLs are hashed",
        "label_map": {},
    },
    {
        "dataset_id": "D05", "name": "PhishVN URL dataset", "lake_dir": "PHISHVN_URL",
        "official_url": "https://zenodo.org/records/22849019",
        "citation": "Nguyen Vu T., PhishVN: A Time-Stamped Vietnamese URL Phishing Dataset with Impersonation-"
                    "Scenario Labels and Confidence Tiers, Zenodo (2026), doi:10.5281/zenodo.22849019",
        "license": "CC BY 4.0", "doi": "10.5281/zenodo.22849019", "zenodo_record": "22849019",
        "peer_reviewed": False, "modalities": ["url", "timestamp", "confidence_tier"], "real_or_synthetic": "real",
        "acquire": {"method": "zenodo", "record": "22849019",
                    "note": "Open tier also on Mendeley Data doi:10.17632/b97hxbxtpd.5. v1.9: the Zenodo record holds no URL "
                            "table (no D05 row was usable in the GPU run of 2026-12-16); the open-tier package "
                            "PhishVN_v3.1.1_open.zip (CC BY 4.0, 53,116 URLs) is used together with it when you put it in "
                            "DATA_INBOX (data/dataset_url.csv, the full record table)"},
        "local_complements": True,
        "role": "geographic + temporal external URL test; gold/silver tiers preserved",
        "label_map": {"phishing": 1, "phish": 1, "malicious": 1, "scam": 1, "fraud": 1, "legitimate": 0, "legit": 0, "benign": 0,
                      "safe": 0, "clean": 0, 1: 1, 0: 0},
    },
    {
        "dataset_id": "D06", "name": "PhiUSIIL Phishing URL", "lake_dir": "PHIUSIIL",
        "official_url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
        "citation": "Prasad A., Chandra S., PhiUSIIL: A diverse security profile empowered phishing URL detection "
                    "framework..., Computers & Security 136 (2024) 103545, doi:10.1016/j.cose.2023.103545",
        "license": "CC BY 4.0", "doi": "10.1016/j.cose.2023.103545", "peer_reviewed": True,
        "modalities": ["url", "url_features"], "real_or_synthetic": "real",
        "acquire": {"method": "http", "url": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"},
        "role": "supplementary URL baselines (after overlap audit)",
        "label_map": {1: 0, 0: 1},
    },
    {
        "dataset_id": "D07", "name": "PhishTank archived snapshots", "lake_dir": "PHISHTANK",
        "official_url": "https://phishtank.org/", "citation": "PhishTank, Cisco Talos Intelligence Group",
        "license": "PhishTank terms of use (API key required for feed)", "doi": "", "peer_reviewed": False,
        "modalities": ["url", "submission_time"], "real_or_synthetic": "real",
        "acquire": {"method": "withdrawn",
                    "reason": "the PhishTank feed needs an API key; dated positives come from PhreshPhish's temporal test split"},
        "role": "withdrawn in v1.6 (was: optional temporal positives)", "label_map": {},
    },
    {
        "dataset_id": "D08", "name": "B-PhishQR artifacts", "lake_dir": "B_PHISHQR",
        "official_url": "https://github.com/Rouwa/QRCodeApplication",
        "citation": "Yalda R., Khan A., Nepal N., B-PhishQR, Telematics and Informatics Reports 21 (2026) 100289, "
                    "doi:10.1016/j.teler.2025.100289",
        "license": "UNKNOWN", "doi": "10.1016/j.teler.2025.100289", "peer_reviewed": True,
        "modalities": ["code_only"], "real_or_synthetic": "n/a",
        "acquire": {"method": "withdrawn", "url": "https://github.com/Rouwa/QRCodeApplication",
                    "reason": "related-work comparison only (code, no labelled data); nothing is downloaded"},
        "role": "related-work comparison of cryptographic verification (NOT a labelled classification dataset)",
        "label_map": {},
    },
    {
        "dataset_id": "D09", "name": "ADAPT-PHISH artifacts", "lake_dir": "ADAPT_PHISH",
        "official_url": "https://doi.org/10.1109/ACCESS.2026.3756543",
        "citation": "Khayati M., Bourigue R., Ait Omar D., Baslam M., ADAPT-PHISH: Leakage-Audited Cross-Corpus Evaluation of "
                    "Phishing URL Detectors and a Negative Result on Evidence-Gated Adaptation. IEEE Access 14 (2026) "
                    "183806-183841, doi:10.1109/ACCESS.2026.3756543",
        "license": "UNKNOWN", "doi": "10.1109/ACCESS.2026.3756543", "peer_reviewed": True, "modalities": ["url"],
        "real_or_synthetic": "real",
        "acquire": {"method": "withdrawn", "url": "https://github.com/KHAYAATI/ADAPT-PHISH",
                    "reason": "prior work of the authors (IEEE Access 2026); no data are taken from it; cited only"},
        "role": "prior work of the authors (cited); no data are taken from it", "label_map": {},
    },
    {
        "dataset_id": "D10", "name": "Quishing awareness survey (Binus)", "lake_dir": "ADDITIONAL_DATASETS",
        "official_url": "https://zenodo.org/records/23854556",
        "citation": "Syamsuar D., Dataset of Analysis of QR Code Phishing (Quishing) Awareness..., Zenodo (2026), "
                    "doi:10.5281/zenodo.23854556",
        "license": "UNKNOWN (check record)", "doi": "10.5281/zenodo.23854556", "zenodo_record": "23854556",
        "peer_reviewed": False, "modalities": ["survey"], "real_or_synthetic": "real",
        "acquire": {"method": "withdrawn", "record": "23854556",
                    "reason": "human-factors survey: context only, not used for training or evaluation; cited only"},
        "role": "context only (human factors); not used for detector training", "label_map": {},
    },
    {
        "dataset_id": "D12", "name": "Federated Phishing URLs (flwrlabs)", "lake_dir": "FED_PHISHING_URLS",
        "official_url": "https://huggingface.co/datasets/flwrlabs/fed-phishing-urls",
        "citation": "Flower Labs, Federated Phishing URLs (derived from ealvaradob/phishing-dataset urls.json and "
                    "kmack/Phishing_urls), Hugging Face dataset (2026)",
        "license": "Apache-2.0 (dataset card)", "doi": "", "peer_reviewed": False,
        "modalities": ["url"], "real_or_synthetic": "real (aggregated public URL lists)",
        "acquire": {"method": "huggingface", "repo_id": "flwrlabs/fed-phishing-urls", "revision": "main",
                    "columns": ["url", "label"], "note": "1.13 M URLs (1,019,074 train / 113,232 test), url/label/client_id"},
        "role": "external validation (cross-source, large); labels 1 = phishing/malicious, 0 = benign",
        "label_map": {0: 0, 1: 1},
    },
    {
        "dataset_id": "D13", "name": "Web page phishing detection (Hannousse & Yahiouche)", "lake_dir": "HANNOUSSE_URL",
        "official_url": "https://huggingface.co/datasets/pirocheto/phishing-url",
        "citation": "Hannousse A., Yahiouche S., Towards benchmark datasets for machine learning based website phishing "
                    "detection: an experimental study, Eng. Appl. Artif. Intell. 104 (2021) 104347; arXiv:2010.12847",
        "license": "CC BY 4.0 (Hugging Face mirror)", "doi": "10.1016/j.engappai.2021.104347", "peer_reviewed": True,
        "modalities": ["url", "url_features"], "real_or_synthetic": "real",
        "acquire": {"method": "huggingface", "repo_id": "pirocheto/phishing-url", "revision": "main",
                    "columns": ["url", "status"], "note": "11,430 balanced URLs (7.7k train / 3.8k test)"},
        "role": "small, peer-reviewed external test (zero-shot)",
        "label_map": {"phishing": 1, "legitimate": 0},
    },
    {
        "dataset_id": "D14", "name": "Ebbu2017 phishing URL dataset (Sahingoz et al.)", "lake_dir": "EBBU2017",
        "official_url": "https://github.com/ebubekirbbr/pdd",
        "citation": "Sahingoz O.K., Buber E., Demir O., Diri B., Machine learning based phishing detection from URLs, "
                    "Expert Systems with Applications 117 (2019) 345-357",
        "license": "public GitHub repository (no licence file; research use, cite the paper)", "doi": "10.1016/j.eswa.2018.09.029",
        "peer_reviewed": True, "modalities": ["url"], "real_or_synthetic": "real",
        "acquire": {"method": "github_raw", "owner": "ebubekirbbr", "repo": "pdd", "commit": "90b394d8f9fb5d5dc48400e8bf46b001ce42999f",
                    "files": ["input/data_legitimate_36400.json", "input/data_phishing_37175.json"],
                    "note": "73,575 URLs (36,400 legitimate / 37,175 phishing), JSON lists; pinned commit; GitHub only (no HF/UCI needed)"},
        "role": "external test (zero-shot); development fallback where Hugging Face and UCI are unreachable; "
                "N19 example: legitimate URLs carry a scheme, phishing URLs mostly do not (formatting shortcut)",
        "label_from_filename": {"legitimate": 0, "phishing": 1},
        "label_map": {0: 0, 1: 1},
    },
    {
        "dataset_id": "D15", "name": "1000 Images of Malicious and Benign QR codes 2025 (Galadima)", "lake_dir": "QR1000_GALADIMA",
        "official_url": "https://data.mendeley.com/datasets/cmhh7744sp/1",
        "citation": "Galadima S., Dataset of 1000 Images of Malicious and Benign QR codes 2025, Mendeley Data, V1 (2025), "
                    "doi:10.17632/cmhh7744sp.1",
        "license": "CC BY 4.0", "doi": "10.17632/cmhh7744sp.1", "peer_reviewed": False,
        "usage_terms": "Mendeley Data record checked 2026-12-17: CC BY 4.0; 500 malicious and 500 benign URLs rendered as QR "
                       "images by the publisher",
        "modalities": ["qr_image"], "real_or_synthetic": "real URLs; QR images rendered by the publisher",
        "acquire": {"method": "local", "url": "https://data.mendeley.com/datasets/cmhh7744sp/1",
                    "note": "Mendeley's 'Download all' needs a browser: the notebook finds the folder (benign_qr_images_500 / "
                            "malicious_qr_images_500) in DATA_INBOX or inside an archive put there"},
        "role": "public real-QR image set: E36 shortcut audit and transfer test of the Track B detector (supplementary)",
        "label_from_folder": {"benign": 0, "malicious": 1},
        "label_map": {0: 0, 1: 1},
    },
    {
        "dataset_id": "D16", "name": "Multi-version Benign & Malicious QR codes (Kaggle, samahsadiq)", "lake_dir": "QR_MULTIVERSION",
        "official_url": "https://www.kaggle.com/datasets/samahsadiq/multiversion-benign-malicious-qr-codes-dataset",
        "citation": "samahsadiq (Kaggle), Multi-version Benign & Malicious QR codes dataset, Kaggle, "
                    "https://www.kaggle.com/datasets/samahsadiq/multiversion-benign-malicious-qr-codes-dataset (accessed 2026-12-17)",
        "license": "UNKNOWN (not stated on the Kaggle page, checked 2026-12-17)", "doi": "", "peer_reviewed": False,
        "usage_terms": "Kaggle page checked 2026-12-17: 700 QR codes, the same 100 URLs (50 benign, 50 malicious) in folders "
                       "for versions 2, 6, 7, 10, 20, 30 and 40; downloading needs a Kaggle account",
        "modalities": ["qr_image"], "real_or_synthetic": "real URLs; QR images rendered by the publisher at chosen versions",
        "acquire": {"method": "local", "url": "https://www.kaggle.com/datasets/samahsadiq/multiversion-benign-malicious-qr-codes-dataset",
                    "note": "Kaggle needs an account and the notebook never asks for credentials: it finds the folder "
                            "(version_N/benign, version_N/malicious) in DATA_INBOX or inside an archive put there"},
        "role": "public real-QR set with the same URLs at several versions: E36 version probe and transfer test (supplementary)",
        "label_from_folder": {"benign": 0, "malicious": 1},
        "payload_unwrap": "pandas_series_repr",
        "label_map": {0: 0, 1: 1},
    },
    {
        "dataset_id": "D11", "name": "CF-QRBench (this work)", "lake_dir": None,
        "official_url": "generated", "citation": "this work", "license": "CC BY 4.0 (manifests only)",
        "doi": "", "peer_reviewed": False, "modalities": ["qr_image"],
        "real_or_synthetic": "synthetic counterfactual renders of labelled payloads",
        "acquire": {"method": "generated"}, "role": "counterfactual benchmark (C1)", "label_map": {},
    },
]

UNVERIFIED_SOURCES = [
    {"name": "QRPhishNet (qrphishnet.com)", "status": "REJECTED", "reason": "no verifiable dataset or publisher"},
    {"name": "Anti-Phish QR Set (antiphishqr.com)", "status": "REJECTED", "reason": "no verifiable dataset or publisher"},
    {"name": "PhishTank QR Dataset 50K+", "status": "REJECTED", "reason": "PhishTank publishes URLs, not a QR dataset"},
]


PEER_REVIEW_STATUS = {
    "D01": "preprint", "D02": "preprint", "D03": "peer_reviewed", "D04": "data_record", "D05": "data_record",
    "D06": "peer_reviewed", "D07": "not_applicable", "D08": "peer_reviewed", "D09": "peer_reviewed",
    "D10": "data_record", "D11": "this_work", "D12": "data_record", "D13": "peer_reviewed", "D14": "peer_reviewed",
    "D15": "data_record", "D16": "data_record",
}
PEER_REVIEW_LABELS = {"peer_reviewed": "peer-reviewed", "preprint": "preprint", "data_record": "data record",
                      "not_applicable": "community feed", "unpublished": "unpublished", "this_work": "this work"}
STATUS_VALUES = ("active", "cited_only", "withdrawn", "generated")
REQUIRED_KEYS = ("dataset_id", "name", "official_url", "citation", "license", "doi", "peer_reviewed",
                 "modalities", "real_or_synthetic", "acquire", "role", "label_map")


def _status(d: dict) -> str:
    method = d["acquire"].get("method", "")
    if method == "generated":
        return "generated"
    if method == "withdrawn":
        return "withdrawn" if d["dataset_id"] == "D07" else "cited_only"
    return "active"


def _redistribution(d: dict) -> str:
    lic = d["license"]
    if d["dataset_id"] == "D11":
        return "allowed (CC BY 4.0, manifests only)"
    if lic.startswith(("CC BY", "Apache-2.0")):
        return "allowed with attribution"
    if lic.startswith("UNKNOWN"):
        return "not allowed (licence unknown): local use only, cite the source"
    if "no licence file" in lic:
        return "not allowed (no licence = all rights reserved): local use only, cite the paper"
    return "not allowed (publisher terms of use): local use only"


def _annotate_and_validate() -> None:
    ids = [d["dataset_id"] for d in DATASETS]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"registry: duplicate dataset_id {dup}")
    if set(ids) != set(PEER_REVIEW_STATUS):
        raise ValueError(f"registry: PEER_REVIEW_STATUS out of sync: {sorted(set(ids) ^ set(PEER_REVIEW_STATUS))}")
    for d in DATASETS:
        miss = [k for k in REQUIRED_KEYS if k not in d]
        if miss:
            raise ValueError(f"registry: {d['dataset_id']} misses {miss}")
        d["status"] = _status(d)
        d["peer_review_status"] = PEER_REVIEW_STATUS[d["dataset_id"]]
        d["redistribution"] = _redistribution(d)
        d.setdefault("usage_terms", "")
        if d["status"] not in STATUS_VALUES or d["peer_review_status"] not in PEER_REVIEW_LABELS:
            raise ValueError(f"registry: {d['dataset_id']} has an invalid status")
        if bool(d["peer_reviewed"]) != (d["peer_review_status"] == "peer_reviewed"):
            raise ValueError(f"registry: {d['dataset_id']} peer_reviewed disagrees with peer_review_status")


_annotate_and_validate()


def write_registry(root: Path) -> Path:
    out = Path(root) / "01_DATA_LAKE" / "00_REGISTRY" / "dataset_registry.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(DATASETS, key=lambda d: d["dataset_id"])
    out.write_text(json.dumps({"datasets": ordered, "rejected_sources": UNVERIFIED_SOURCES}, indent=2), encoding="utf-8")
    lic = {d["dataset_id"]: {"name": d["name"], "license": d["license"], "redistribution": d["redistribution"],
                             "usage_terms": d["usage_terms"]} for d in ordered}
    (out.parent / "licenses.json").write_text(json.dumps(lic, indent=2), encoding="utf-8")
    return out


def get(ds_id: str) -> dict:
    return next(d for d in DATASETS if d["dataset_id"] == ds_id)
