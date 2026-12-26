"""v1.8 regression tests — Google Colab edition: resumable rendering, atomic registry, small-machine parallelism, COLAB_T4
profile, corrected references, release and validation fixes."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_SRC"))

from cipherqr import parallel as PA
from cipherqr.config import PROFILES
from cipherqr.experiments import Registry

PAYLOADS = [f"https://shop{i % 37}.example.invalid/{'a' * (i % 50)}/item?id={i}" for i in range(260)]


def _single_pass(payloads, chunk, **kw):
    """The v1.7 behaviour: one pass over every chunk."""
    res = [PA.render_chunk(payloads[a:b], kw.get("salt", "large"), kw.get("heldout", False), 64, kw.get("pad_version"))
           for a, b in PA.chunked(len(payloads), chunk)]
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), [t for r in res for t in r[2]]


@pytest.mark.parametrize("keep", ["0", "1"])
def test_render_parts_are_bit_identical_to_a_single_pass(tmp_path, monkeypatch, keep):
    monkeypatch.setenv("CIPHERQR_KEEP_RENDER_PARTS", keep)
    x0, ok0, meta0 = _single_pass(PAYLOADS, 40, pad_version=None)
    mm, ok, meta = PA.render_to_memmap(PAYLOADS, tmp_path / "dev.npy", n_jobs=1, chunk=40, part_size=80)
    assert np.array_equal(np.asarray(mm), x0) and np.array_equal(ok, ok0) and [tuple(t) for t in meta] == [tuple(t) for t in meta0]
    parts = list((tmp_path / "dev.npy.parts").glob("*/part_*.npy")) if (tmp_path / "dev.npy.parts").exists() else []
    assert (len(parts) == 4) if keep == "1" else (parts == [])
    if keep == "1":
        assert list((tmp_path / "dev.npy.parts").glob("*/COMPLETE"))


def test_render_resumes_after_an_interruption_and_reuses_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CIPHERQR_KEEP_RENDER_PARTS", "1")
    calls, real = [], PA.render_chunk

    def flaky(payloads, *a):
        calls.append(len(payloads))
        if len(calls) == 5:
            raise KeyboardInterrupt("disconnected")
        return real(payloads, *a)
    monkeypatch.setattr(PA, "render_chunk", flaky)
    with pytest.raises(KeyboardInterrupt):
        PA.render_to_memmap(PAYLOADS, tmp_path / "ext.npy", n_jobs=1, chunk=40, part_size=80, salt="ext", heldout=True)
    pdir = next((tmp_path / "ext.npy.parts").iterdir())
    assert sorted(p.name for p in pdir.glob("part_*.npy")) == ["part_00000.npy", "part_00001.npy"]
    assert not list(pdir.glob("*.tmp"))
    calls.clear()
    monkeypatch.setattr(PA, "render_chunk", lambda p, *a: (calls.append(len(p)), real(p, *a))[1])
    mm, ok, meta = PA.render_to_memmap(PAYLOADS, tmp_path / "ext.npy", n_jobs=1, chunk=40, part_size=80, salt="ext", heldout=True)
    assert sum(calls) == len(PAYLOADS) - 160
    x0, ok0, meta0 = _single_pass(PAYLOADS, 40, salt="ext", heldout=True)
    assert np.array_equal(np.asarray(mm), x0) and np.array_equal(ok, ok0)
    calls.clear()
    PA.render_to_memmap(PAYLOADS, tmp_path / "ext.npy", n_jobs=1, chunk=40, part_size=80, salt="ext", heldout=True)
    assert calls == []


def test_registry_is_written_atomically_and_survives_a_cut_file(tmp_path, capsys):
    reg = Registry(tmp_path, "COLAB_T4", "abc")
    with reg.run("E99_test") as r:
        r["x"] = 1
    p = tmp_path / "06_EXPERIMENTS" / "experiment_registry.json"
    assert json.loads(p.read_text(encoding="utf-8"))["E99_test"]["status"] == "COMPLETED"
    assert not list(p.parent.glob("*.tmp"))
    p.write_text('{"E99_test": {"status": "COMPL', encoding="utf-8")
    reg2 = Registry(tmp_path, "COLAB_T4", "abc")
    assert reg2.data == {} and list(p.parent.glob("experiment_registry.unreadable_*.json"))
    assert "unreadable" in capsys.readouterr().out


def test_small_machines_use_every_core(monkeypatch):
    from cipherqr import pipeline as P
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert PA.n_jobs_default() == 2
    hw = P.hardware_config("cpu")
    assert hw["n_jobs"] == 2 and hw["torch_threads"] == 2
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    assert PA.n_jobs_default() == 14 and P.hardware_config("cpu")["n_jobs"] == 14


def test_colab_profile_has_the_science_of_the_workstation_profile():
    a, b = asdict(PROFILES["COLAB_T4"]), asdict(PROFILES["GPU_WORKSTATION"])
    assert {k: v for k, v in a.items() if k != "name"} == {k: v for k, v in b.items() if k != "name"}


def test_registry_cites_the_published_versions():
    from cipherqr import registry as RG
    by = {d["dataset_id"]: d for d in RG.DATASETS}
    assert "AIAI 2026" in by["D03"]["citation"] and "pp. 194-206" in by["D03"]["citation"] and "OLA" not in by["D03"]["citation"]
    assert by["D09"]["doi"] == "10.1109/ACCESS.2026.3756543" and by["D09"]["peer_reviewed"] is True
    assert RG.PEER_REVIEW_STATUS["D09"] == "peer_reviewed"


def test_release_skips_resume_state_and_validation_finds_a_versioned_notebook(tmp_path):
    import shutil
    import subprocess
    proj = tmp_path / "CIPHER_QR"
    (proj / "14_REPRODUCIBILITY").mkdir(parents=True)
    shutil.copy(ROOT / "14_REPRODUCIBILITY" / "package_release.py", proj / "14_REPRODUCIBILITY")
    (proj / "06_EXPERIMENTS" / "resume").mkdir(parents=True)
    (proj / "06_EXPERIMENTS" / "resume" / "state_after_stage.pt").write_bytes(b"x" * 10)
    (proj / "06_EXPERIMENTS" / "experiment_registry.json").write_text("{}", encoding="utf-8")
    (proj / ".mirror_restored").write_text("t", encoding="utf-8")
    out = tmp_path / "rel.zip"
    subprocess.run([sys.executable, str(proj / "14_REPRODUCIBILITY" / "package_release.py"), str(out)], check=True, capture_output=True)
    import zipfile
    names = zipfile.ZipFile(out).namelist()
    assert "CIPHER_QR/06_EXPERIMENTS/experiment_registry.json" in names
    assert not [n for n in names if "/resume/" in n or ".mirror" in n]
    src = (ROOT / "validate_project.py").read_text(encoding="utf-8")
    assert 'glob("CIPHER_QR_MASTER*.ipynb")' in src


def test_colab_detection_is_safe_without_the_google_package():
    from cipherqr.env import _in_colab, environment_report
    assert _in_colab() in (True, False)
    assert "colab" in environment_report(None)
