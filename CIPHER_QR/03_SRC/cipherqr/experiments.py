"""Experiment registry with run IDs, config/manifest hashes, statuses and resume."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

STATUSES = ["NOT_RUN", "RUNNING", "COMPLETED", "FAILED", "BLOCKED", "NOT_APPLICABLE"]


def _git_commit(root):
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


class Registry:
    def __init__(self, root: Path, profile: str, config_hash: str):
        self.root = Path(root)
        self.path = self.root / "06_EXPERIMENTS" / "experiment_registry.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except ValueError as e:
                aside = self.path.with_name(f"{self.path.stem}.unreadable_{time.strftime('%Y%m%d_%H%M%S')}.json")
                os.replace(self.path, aside)
                print(f"[registry] {self.path.name} was unreadable ({e}); kept as {aside.name}, starting a new registry")
        self.profile, self.config_hash = profile, config_hash

    def save(self):
        """v1.8: written to a temporary file and renamed, so the registry on disk is always complete."""
        text = json.dumps(self.data, indent=2, default=str)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        try:
            os.replace(tmp, self.path)
        except PermissionError:
            self.path.write_text(text, encoding="utf-8")

    def status(self, exp_id):
        return self.data.get(exp_id, {}).get("status", "NOT_RUN")

    def set(self, exp_id, status, **kw):
        rec = self.data.setdefault(exp_id, {})
        rec.update({"status": status, "profile": self.profile, **kw})
        self.save()

    @contextmanager
    def run(self, exp_id, seed=None, manifest_hash="", resume=True, critical=False, **meta):
        """with reg.run('E07_cis', seed=42) as r: ... r['metrics'] = {...}"""
        if resume and self.status(exp_id) == "COMPLETED" and self.data[exp_id].get("config_hash") == self.config_hash:
            r = {"skipped": True, **self.data[exp_id]}
            yield r
            return
        r = {"run_id": uuid.uuid4().hex[:12], "config_hash": self.config_hash, "dataset_manifest_hash": manifest_hash,
             "source_commit": _git_commit(self.root), "seed": seed, "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "hardware": platform.processor() or platform.machine(), "skipped": False, **meta}
        self.data[exp_id] = {}
        self.set(exp_id, "RUNNING", **r)
        t = time.perf_counter()
        try:
            yield r
            r["runtime_s"] = round(time.perf_counter() - t, 2)
            r["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            st = r.pop("status", "COMPLETED")
            self.set(exp_id, st, **{k: v for k, v in r.items() if k != "skipped"})
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            r["traceback"] = traceback.format_exc()[-3000:]
            self.set(exp_id, "FAILED", **{k: v for k, v in r.items() if k != "skipped"})
            log = self.root / "13_LOGS" / f"{exp_id}_error.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(r["traceback"], encoding="utf-8")
            print(f"[FAILED] {exp_id}: {r['error']} (see {log})")
            if critical:
                raise RuntimeError(f"critical stage {exp_id} failed: {r['error']}") from e

    def summary(self):
        import pandas as pd
        rows = [{"experiment": k, "status": v.get("status"), "profile": v.get("profile"), "runtime_s": v.get("runtime_s"),
                 "error": v.get("error", "")[:120], "reason": v.get("reason", "")} for k, v in sorted(self.data.items())]
        return pd.DataFrame(rows)


def manifest_hash(df) -> str:
    return hashlib.sha256("\n".join(sorted(df["sample_id"].astype(str))).encode()).hexdigest()[:16]


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    return path
