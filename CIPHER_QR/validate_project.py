"""Checks the acceptance criteria that can be verified mechanically and writes 14_REPRODUCIBILITY/validation_report.json.
  python validate_project.py [--env-only]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT / "03_SRC"))
from cipherqr.env import environment_report
rep = {"environment": environment_report(ROOT)}
ok = not rep["environment"]["missing_required"]
if "--env-only" not in sys.argv:
    chk = {}
    import os
    _nb_dirs = [ROOT, ROOT.parent, ROOT / "02_NOTEBOOKS"] + [Path(p) for p in (os.environ.get("CIPHERQR_NOTEBOOK_DIR"), "/content") if p]
    chk["master_notebook"] = any(d.is_dir() and any(d.glob("CIPHER_QR_MASTER*.ipynb")) for d in _nb_dirs)
    chk["source_package"] = (ROOT / "03_SRC/cipherqr/pipeline.py").exists()
    chk["registry"] = (ROOT / "01_DATA_LAKE/00_REGISTRY/dataset_registry.json").exists()
    chk["sha256sums"] = (ROOT / "01_DATA_LAKE/11_CHECKSUMS/SHA256SUMS.txt").exists()
    chk["lineage"] = any((ROOT / "01_DATA_LAKE/10_PROVENANCE").glob("lineage_*.parquet"))
    la = ROOT / "07_RESULTS/leakage/leakage_audit.json"
    chk["leakage_assertions_passed"] = la.exists() and json.loads(la.read_text(encoding="utf-8"))["assertions_passed"]
    reg = ROOT / "06_EXPERIMENTS/experiment_registry.json"
    R = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {}
    chk["experiments_completed"] = sum(v.get("status") == "COMPLETED" for v in R.values())
    chk["experiments_failed"] = [k for k, v in R.items() if v.get("status") == "FAILED"]
    chk["experiments_blocked"] = [k for k, v in R.items() if v.get("status") == "BLOCKED"]
    chk["profiles"] = sorted({v.get("profile") for v in R.values()})
    chk["figures"] = len(list((ROOT / "08_FIGURES").glob("*.pdf")))
    chk["tables"] = len(list((ROOT / "09_TABLES").glob("*.tex")))
    pr = ROOT / "07_RESULTS/final_summary/publication_readiness.json"
    chk["publication_readiness"] = json.loads(pr.read_text(encoding="utf-8"))["publication_readiness"] if pr.exists() else "NOT_READY"
    rep["checks"] = chk
    ok = ok and chk["source_package"] and chk["leakage_assertions_passed"] and not chk["experiments_failed"]
rep["ok"] = bool(ok)
(ROOT / "14_REPRODUCIBILITY/validation_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
print(json.dumps(rep.get("checks", {"missing_required": rep["environment"]["missing_required"]}), indent=1, default=str)); sys.exit(0 if ok else 1)
