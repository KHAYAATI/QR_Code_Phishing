"""Builds CIPHER_QR_FULL_RESEARCH.zip without raw/restricted data, payload-bearing tables, caches or checkpoints.
Payload-bearing files (malicious URLs) are replaced by their manifests + SHA-256; re-create them with download_datasets.py."""
import hashlib, json, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = ["01_DATA_LAKE/01_RAW_IMMUTABLE", "01_DATA_LAKE/02_BRONZE", "01_DATA_LAKE/03_SILVER", "01_DATA_LAKE/04_GOLD",
                "01_DATA_LAKE/12_QUARANTINE", "06_EXPERIMENTS/resume", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv"]
EXCLUDE_FILES = ["06_EXPERIMENTS/state_checkpoint.pt", "07_RESULTS/leakage/removed_duplicates.parquet"]
out = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "CIPHER_QR_FULL_RESEARCH.zip").resolve()
if out.suffix.lower() != ".zip":
    sys.exit(f"refusing to write the release to {out}: the output must be a .zip file")
if out.exists() and ROOT in out.parents and out.suffix.lower() != ".zip":
    sys.exit(f"refusing to overwrite project file {out}")
manifest = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_dir() or p.resolve() == out or p.suffix.lower() in (".zip", ".tmp") or p.name.startswith(".mirror") or any(rel.startswith(d) or f"/{d}/" in f"/{rel}" for d in EXCLUDE_DIRS) or rel in EXCLUDE_FILES:
            continue
        z.write(p, f"CIPHER_QR/{rel}")
        manifest.append({"path": rel, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    z.writestr("CIPHER_QR/14_REPRODUCIBILITY/release_manifest.json", json.dumps(manifest, indent=1))
print(out, len(manifest), "files")
