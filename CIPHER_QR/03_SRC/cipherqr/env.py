"""Environment and hardware verification (OS, Python, RAM, disk, GPU, CUDA, capability)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

REQUIRED = ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow", "duckdb", "PIL", "cv2",
            "zxingcpp", "segno", "qrcode", "imagehash", "tldextract", "rapidfuzz", "torch",
            "xgboost", "lightgbm", "nbformat", "nbclient", "psutil", "yaml", "openpyxl", "joblib"]
OPTIONAL = ["pyzbar.pyzbar", "catboost", "optuna", "shap", "captum", "torch_geometric", "datasets",
            "huggingface_hub", "transformers", "sentence_transformers", "pytesseract", "paddleocr",
            "onnx", "onnxruntime", "mlflow", "torchvision", "fastapi"]


def _ver(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "ok")
    except Exception as e:
        return f"MISSING ({type(e).__name__})"


def _in_colab() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def environment_report(root: Path | None = None) -> dict:
    import psutil
    rep = {
        "os": platform.platform(), "python": sys.version.split()[0], "executable": sys.executable,
        "venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "cpu_count": psutil.cpu_count(),
        "colab": _in_colab(),
        "disk_free_gb": round(shutil.disk_usage(str(root or ".")).free / 2**30, 2),
        "required": {m: _ver(m) for m in REQUIRED},
        "optional": {m: _ver(m) for m in OPTIONAL},
        "gpu": None,
    }
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            rep["gpu"] = {"name": p.name, "memory_gb": round(p.total_memory / 2**30, 2),
                          "compute_capability": f"{cap[0]}.{cap[1]}",
                          "bf16_supported": cap[0] >= 8,
                          "amp_dtype": "bfloat16" if cap[0] >= 8 else ("float16" if cap[0] >= 7 else "float32")}
    except Exception as e:
        rep["torch"] = f"MISSING ({e})"
    rep["missing_required"] = [m for m, v in rep["required"].items() if str(v).startswith("MISSING")]
    if root:
        Path(root, "14_REPRODUCIBILITY").mkdir(parents=True, exist_ok=True)
        Path(root, "14_REPRODUCIBILITY", "environment_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def smoke_train_test(device: str = "cpu") -> dict:
    """Tiny CPU/GPU training test: verifies autograd + optimizer on the selected device."""
    import torch
    torch.manual_seed(0)
    x = torch.randn(256, 8, device=device)
    y = (x[:, 0] + x[:, 1] > 0).float()
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(100):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x).squeeze(1), y)
        loss.backward()
        opt.step()
    acc = ((m(x).squeeze(1) > 0).float() == y).float().mean().item()
    return {"device": device, "final_loss": float(loss), "train_acc": acc, "status": "COMPLETED" if acc > 0.9 else "FAILED"}
