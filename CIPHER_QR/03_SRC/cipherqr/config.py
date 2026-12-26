"""Project configuration, execution profiles, data-lake layout and seeding."""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SEEDS = [42, 123, 2026, 3407, 7777]
SEEDS10 = SEEDS + [1, 7, 13, 99, 314]
SEEDS16 = SEEDS10 + [2718, 1618, 8888, 555, 31337, 90210]

DATA_LAKE_DIRS = [
    "00_RESEARCH/literature", "00_RESEARCH/references", "00_RESEARCH/novelty_registry",
    "00_RESEARCH/research_protocol",
    "01_DATA_LAKE/00_REGISTRY",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/CIC_TRAP4PHISH", "01_DATA_LAKE/01_RAW_IMMUTABLE/PHRESHPHISH",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/TRAD_CHEHAB", "01_DATA_LAKE/01_RAW_IMMUTABLE/PHISHVN_QR",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/PHISHVN_URL", "01_DATA_LAKE/01_RAW_IMMUTABLE/PHIUSIIL",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/PHISHTANK", "01_DATA_LAKE/01_RAW_IMMUTABLE/B_PHISHQR",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/ADAPT_PHISH", "01_DATA_LAKE/01_RAW_IMMUTABLE/ADDITIONAL_DATASETS",
    "01_DATA_LAKE/01_RAW_IMMUTABLE/FED_PHISHING_URLS", "01_DATA_LAKE/01_RAW_IMMUTABLE/HANNOUSSE_URL",
    "01_DATA_LAKE/14_CONTRACTS", "01_DATA_LAKE/15_METADATA_CROISSANT", "01_DATA_LAKE/16_LINEAGE_PROV",
    "01_DATA_LAKE/02_BRONZE", "01_DATA_LAKE/03_SILVER", "01_DATA_LAKE/04_GOLD",
    "01_DATA_LAKE/05_REAL_WORLD", "01_DATA_LAKE/06_COUNTERFACTUAL", "01_DATA_LAKE/07_ROBUSTNESS",
    *[f"01_DATA_LAKE/08_SPLITS/{s}" for s in (
        "train", "validation", "calibration", "test_internal", "validation_external",
        "test_external", "test_temporal", "test_geographic", "test_generator_disjoint",
        "test_missing_evidence")],
    "01_DATA_LAKE/09_MANIFESTS", "01_DATA_LAKE/10_PROVENANCE", "01_DATA_LAKE/11_CHECKSUMS",
    "01_DATA_LAKE/12_QUARANTINE", "01_DATA_LAKE/13_DOCUMENTATION",
    "02_NOTEBOOKS", "03_SRC", "04_CONFIGS", "05_MODELS", "06_EXPERIMENTS",
    *[f"07_RESULTS/{s}" for s in (
        "data_audit", "leakage", "baselines", "counterfactual", "decoder_reliability",
        "invariant_learning", "evidence_graph", "progressive_acquisition", "selective_prediction",
        "calibration", "internal_test", "external_validation", "external_test", "temporal",
        "geographic", "real_world", "robustness", "missing_modalities", "prevalence", "ablations",
        "statistical_tests", "explainability", "computational_cost", "final_summary")],
    "08_FIGURES", "09_TABLES", "10_PAPER_LATEX", "11_TESTS", "12_DEPLOYMENT", "13_LOGS",
    "14_REPRODUCIBILITY",
]


@dataclass
class Profile:
    name: str
    max_samples_per_dataset: int | None
    seeds: list
    epochs: int
    cf_variants_per_payload: int
    bootstrap_iters: int
    robustness_subset: int
    optuna_trials: int
    publication_grade: bool
    ciml_variants: str = "all"
    ciml_epochs: int | None = None
    large_max_urls: int | None = None
    large_seeds: list | None = None
    large_epochs: int = 4
    large_pair_fraction: float = 0.2
    ext_max_urls: int | None = 100_000
    real_seeds: list | None = None
    real_epochs: int = 6
    learning_curve_sizes: tuple = (1000, 5000, 20000, 100000, None)
    real_max_urls: int | None = None

    def to_dict(self):
        return asdict(self)


PROFILES = {
    "SMOKE": Profile("SMOKE", 1500, [42], 2, 2, 200, 300, 0, False, large_max_urls=3000, large_seeds=[42, 123], large_epochs=1,
                     ext_max_urls=3000, real_epochs=1, learning_curve_sizes=(500, 2000, None)),
    "CLOUD_VERIFY": Profile("CLOUD_VERIFY", None, [42], 2, 2, 300, 300, 0, False, ciml_variants="core", ciml_epochs=2,
                            large_max_urls=12000, large_seeds=[42, 123], large_epochs=1, ext_max_urls=12000, real_epochs=1,
                            learning_curve_sizes=(1000, 5000, 20000, None), real_max_urls=150_000, real_seeds=[42]),
    "GPU_WORKSTATION": Profile("GPU_WORKSTATION", None, SEEDS, 6, 3, 1000, 600, 10, False, large_max_urls=None,
                               large_seeds=SEEDS, large_epochs=4, ext_max_urls=100_000, real_epochs=6),
    "COLAB_T4": Profile("COLAB_T4", None, SEEDS, 6, 3, 1000, 600, 10, False, large_max_urls=None,
                        large_seeds=SEEDS, large_epochs=4, ext_max_urls=100_000, real_epochs=6),
    "COLAB_L4": Profile("COLAB_L4", None, SEEDS, 6, 3, 1000, 600, 10, False, large_max_urls=None,
                        large_seeds=SEEDS, large_epochs=4, ext_max_urls=100_000, real_epochs=6),
    "PILOT_FULLDATA": Profile("PILOT_FULLDATA", None, [42], 4, 2, 500, 300, 0, False, ciml_variants="core", ciml_epochs=3,
                              large_max_urls=60000, large_seeds=[42, 123, 2026], large_epochs=2),
    "SANDBOX_VERIFY": Profile("SANDBOX_VERIFY", None, [42], 4, 2, 500, 300, 0, False, ciml_variants="core", ciml_epochs=3,
                              large_max_urls=None, large_seeds=[42, 123, 2026], large_epochs=2),
    "STANDARD": Profile("STANDARD", None, SEEDS10, 6, 3, 1000, 600, 10, False, large_max_urls=None, large_seeds=SEEDS10, large_epochs=4),
    "FULL_RESEARCH": Profile("FULL_RESEARCH", None, SEEDS16, 15, 6, 2000, None, 40, True, large_max_urls=None, large_seeds=SEEDS16, large_epochs=6),
}


@dataclass
class ProjectConfig:
    root: Path
    profile: Profile
    allow_network_downloads: bool = True
    allow_payload_resolution: bool = False
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    @property
    def lake(self) -> Path:
        return self.root / "01_DATA_LAKE"

    def p(self, rel: str) -> Path:
        out = self.root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    def config_hash(self) -> str:
        d = {"profile": self.profile.to_dict(), "allow_net": self.allow_network_downloads,
             "extra": self.extra}
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def init_project(root: str | Path, profile: str = "SMOKE", **kw) -> ProjectConfig:
    root = Path(root).resolve()
    for d in DATA_LAKE_DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    prof = PROFILES[os.environ.get("CIPHERQR_PROFILE", profile)]
    cfg = ProjectConfig(root=root, profile=prof, **kw)
    try:
        import torch
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        cfg.device = "cpu"
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
