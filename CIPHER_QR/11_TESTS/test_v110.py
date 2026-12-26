"""v1.10 regression tests — final Colab edition: device cache of rendered codes, COLAB_L4 profile, exact permutation p-value
for nine periods, N11 verdict in counts, validator independent of the notebook file."""
import itertools
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_SRC"))


def test_colab_l4_is_the_same_science():
    from cipherqr.config import PROFILES
    a, b, c = (asdict(PROFILES[k]) for k in ("COLAB_L4", "COLAB_T4", "GPU_WORKSTATION"))
    for d in (a, b, c):
        d.pop("name")
    assert a == b == c


def _mm(tmp_path, n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = tmp_path / "codes.npy"
    m = np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(n, 1, 8, 8))
    m[:] = rng.integers(0, 2, m.shape, dtype=np.uint8) * 255
    m.flush()
    del m
    return np.load(p, mmap_mode="r")


def test_device_cache_gives_the_same_batches(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from cipherqr import models as M
    from cipherqr.largescale import Rows
    mm = _mm(tmp_path)
    rows = np.random.default_rng(1).permutation(300)[:120]
    views = {"memmap": mm, "rows": Rows(mm, rows), "sorted_rows": Rows(mm, np.sort(rows)),
             "const": Rows(np.broadcast_to(np.zeros((1, 5), np.float32), (300, 5)), rows)}
    idx = np.random.default_rng(2).integers(0, 120, 64)
    monkeypatch.setenv("CIPHERQR_DEVICE_CACHE", "0")
    M.clear_device_cache()
    ref = {k: M.to_batch(v, idx, "cpu").clone() for k, v in views.items()}
    assert not M._DEVICE_CACHE
    monkeypatch.setenv("CIPHERQR_DEVICE_CACHE", "force")
    for k, v in views.items():
        out = M.to_batch(v, idx, "cpu")
        assert out.dtype == ref[k].dtype and torch.equal(out, ref[k]), k
        assert torch.equal(M.to_batch(v, idx, "cpu"), ref[k])
    assert len(M._DEVICE_CACHE) == 4
    plain = np.arange(40, dtype=np.float32).reshape(20, 2)
    M.to_batch(plain, np.arange(5), "cpu")
    assert len(M._DEVICE_CACHE) == 4
    M.clear_device_cache()
    assert not M._DEVICE_CACHE


def test_device_cache_respects_its_budget(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from cipherqr import models as M
    mm = _mm(tmp_path)
    monkeypatch.setenv("CIPHERQR_DEVICE_CACHE", "force")
    monkeypatch.setenv("CIPHERQR_DEVICE_CACHE_GB", str(1000 / 2**30))
    M.clear_device_cache()
    out = M.to_batch(mm, np.arange(10), "cpu")
    assert out.shape == (10, 1, 8, 8) and not M._DEVICE_CACHE


def test_training_is_identical_with_and_without_the_cache(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from cipherqr import models as M
    from cipherqr.invariant import predict_ciml, train_ciml
    from cipherqr.largescale import Rows
    rng = np.random.default_rng(0)
    n = 96
    p = tmp_path / "img.npy"
    m = np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(n, 1, 64, 64))
    m[:] = rng.integers(0, 2, m.shape, dtype=np.uint8) * 255
    m.flush()
    del m
    mm = np.load(p, mmap_mode="r")
    Z = lambda d: np.broadcast_to(np.zeros((1, d), np.float32), (n, d))
    full = {"img": mm, "chars": rng.integers(1, 60, (n, 200)).astype(np.int16), "ctx": Z(512),
            "meta": rng.random((n, 8)).astype(np.float32), "rel": Z(4), "mask": np.ones((n, 4), np.float32),
            "y": rng.integers(0, 2, n).astype(np.float32)}
    tr, va = np.arange(0, 64), np.arange(64, 96)
    sub = lambda rows: {k: (Rows(v, rows) if k in ("img", "ctx", "rel") else np.asarray(v)[rows]) for k, v in full.items()}
    pairs = {"img_a": Rows(mm, np.arange(0, 32)), "img_b": Rows(mm, np.arange(32, 64))}
    outs = []
    for mode in ("0", "force"):
        monkeypatch.setenv("CIPHERQR_DEVICE_CACHE", mode)
        M.clear_device_cache()
        torch.manual_seed(0)
        net, _ = train_ciml(sub(tr), sub(va), cf_pairs=pairs, lam_inv=1.0, lam_con=0.1, lam_rel=0.0, modality_dropout=0.3,
                            epochs=1, bs=32, device="cpu", seed=7)
        outs.append(predict_ciml(net, sub(va), "cpu"))
    M.clear_device_cache()
    assert np.array_equal(outs[0], outs[1])


def test_spearman_perm_is_exact_for_nine_periods():
    from cipherqr.realworld import spearman_perm
    x = np.array([3, 1, 2, 5, 4, 6, 8, 7, 9.0])
    y = np.array([2, 1, 3, 4, 6, 5, 9, 8, 7.0])
    r, p = spearman_perm(x, y)
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    perms = np.array(list(itertools.permutations(ry)))
    rr = np.array([np.corrcoef(rx, q)[0, 1] for q in perms[::97]])
    assert abs(r - np.corrcoef(rx, ry)[0, 1]) < 1e-12
    assert p == spearman_perm(x, y, seed=123)[1]
    assert abs(p - float(np.mean(np.abs(rr) >= abs(r) - 1e-9))) < 0.01
    assert round(p * 362880) == p * 362880


def test_n11_verdict_names_engines_not_seeds():
    from cipherqr.novelty import novel_logic_verdicts
    nl = {"alpha": 0.01, "delta": 0.1, "gamma": 0.01, "N11_ltt_allow_rate": 0.146, "N11_crc_allow_rate": 0.311,
          "N11_ltt_cond_valid_share": 5 / 6, "N11_crc_cond_valid_share": 0.5, "N11_ltt_seeds_with_allow": 6,
          "N11_crc_seeds_with_allow": 10}
    for k in ("N12_visual_state_missed_per_scan", "N12_visual_shared_missed_per_scan", "N12_visual_state_false_block_per_scan",
              "N12_visual_shared_false_block_per_scan", "N13_gate_rate_internal", "N13_gate_rate_shifted", "N13_alarm_rate_internal",
              "N13_alarm_rate_shifted", "N13_abstain_added_internal", "N13_shifted_cost_ungated", "N13_shifted_cost_gated",
              "N13_shifted_coverage_ungated", "N13_shifted_coverage_gated", "N14_corr_minimal", "N14_corr_padded",
              "N14_internal_full_auc_padded", "N14_internal_full_auc_minimal"):
        nl[k] = 0.01
    v = novel_logic_verdicts(nl)["N11"][0]
    assert v.startswith("NOT_SUPPORTED") and "5 of the 6 engines" in v and "CRC in 5 of 10" in v and "of seeds" not in v
    nl["N11_ltt_cond_valid_share"], nl["N11_ltt_seeds_with_allow"] = 1.0, 4
    assert novel_logic_verdicts(nl)["N11"][0].startswith("SUPPORTED (LTT kept phishing among allowed codes <= alpha in 4 of the 4")


def test_validator_does_not_need_the_notebook_file(tmp_path):
    import shutil
    run = tmp_path / "run"
    (run / "03_SRC").mkdir(parents=True)
    shutil.copytree(ROOT / "03_SRC" / "cipherqr", run / "03_SRC" / "cipherqr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "validate_project.py", run / "validate_project.py")
    for d in ("07_RESULTS/leakage", "06_EXPERIMENTS", "14_REPRODUCIBILITY"):
        (run / d).mkdir(parents=True)
    (run / "07_RESULTS/leakage/leakage_audit.json").write_text(json.dumps({"assertions_passed": True}))
    (run / "06_EXPERIMENTS/experiment_registry.json").write_text(json.dumps({"E00": {"status": "COMPLETED", "profile": "COLAB_L4"}}))
    env = {**os.environ, "CIPHERQR_NOTEBOOK_DIR": str(tmp_path / "nowhere")}
    subprocess.run([sys.executable, str(run / "validate_project.py")], capture_output=True, text=True, env=env, cwd=str(run))
    rep = json.loads((run / "14_REPRODUCIBILITY/validation_report.json").read_text())
    c = rep["checks"]
    assert c["source_package"] is True and c["leakage_assertions_passed"] is True and c["experiments_failed"] == []
    assert rep["ok"] == (not rep["environment"]["missing_required"])
