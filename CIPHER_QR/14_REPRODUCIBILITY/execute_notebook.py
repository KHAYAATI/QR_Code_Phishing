"""Execute CIPHER_QR_MASTER.ipynb top-to-bottom (no Jupyter UI needed) and write the executed copy + a cell-error report.

Usage:  python execute_notebook.py <notebook.ipynb> [<output.ipynb>]
Profile/root are taken from the environment (CIPHERQR_PROFILE, CIPHERQR_ROOT), exactly as in the notebook's config cell.
"""
import json
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else src.with_name(src.stem + "_executed.ipynb")
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}})
t0, status = time.time(), "OK"
try:
    client.execute()
except CellExecutionError as e:
    status = f"CELL_ERROR: {str(e)[:2000]}"
finally:
    nbformat.write(nb, out)
code = [c for c in nb.cells if c.cell_type == "code"]
errors = [i for i, c in enumerate(code) if any(o.get("output_type") == "error" for o in c.get("outputs", []))]
rep = {"notebook": src.name, "status": status, "runtime_s": round(time.time() - t0, 1), "code_cells": len(code),
       "executed_cells": sum(c.get("execution_count") is not None for c in code), "cells_with_errors": errors}
Path(out.with_suffix(".report.json")).write_text(json.dumps(rep, indent=1), encoding="utf-8")
print(json.dumps(rep, indent=1))
sys.exit(0 if status == "OK" and not errors else 1)
