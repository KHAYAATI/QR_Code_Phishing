"""v1.4 tests: vectorised CRC (identical to the reference loop), label-shift weights, data contracts, N18 audit, Track C
primitives (fusion weights, base-rate benchmarks, temporal drift, brand split), Croissant/PROV writers, bibliography format.
All run on CPU without network, torch or parquet."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_SRC"))

from cipherqr import datacontracts as DC
from cipherqr import realworld as RW
from cipherqr import selective as SEL


def _crc_reference(p_cal, y_cal, alpha, kind="allow"):
    """v1.3 O(n^2) implementation, kept here as the oracle."""
    p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
    n = len(p_cal)
    grid = np.unique(np.r_[0.0, np.sort(p_cal), 1.0 + 1e-9])
    if kind == "allow":
        ok = [t for t in grid if (n / (n + 1)) * np.mean((y_cal == 1) & (p_cal < t)) + 1 / (n + 1) <= alpha]
        return float(max(ok)) if ok else 0.0
    ok = [t for t in grid if (n / (n + 1)) * np.mean((y_cal == 0) & (p_cal >= t)) + 1 / (n + 1) <= alpha]
    return float(min(ok)) if ok else 1.0 + 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_crc_vectorised_equals_reference(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 600))
    y = rng.integers(0, 2, n)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.25), 0, 1)
    if seed % 2:
        p = np.round(p, 1)
    for a in (0.01, 0.05, 0.2):
        for k in ("allow", "block"):
            assert SEL.crc_threshold(p, y, a, k) == _crc_reference(p, y, a, k)


def test_crc_scales_to_large_calibration():
    import time
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200_000)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    t = time.perf_counter()
    SEL.crc_threshold(p, y, 0.01, "allow")
    SEL.crc_threshold(p, y, 0.01, "block")
    assert time.perf_counter() - t < 5.0


def test_label_shift_weights_reweight_prevalence():
    y = np.r_[np.ones(450), np.zeros(550)]
    w = SEL.label_shift_weights(y, 0.01)
    assert np.isclose((w * y).sum() / w.sum(), 0.01)
    assert np.isclose(w.mean(), 1.0)


def test_weighted_crc_is_stricter_for_block_at_low_prevalence():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 20000)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.18), 0, 1)
    t_u = SEL.crc_threshold(p, y, 0.01, "block")
    t_w = SEL.crc_threshold(p, y, 0.01, "block", weights=SEL.label_shift_weights(y, 0.001))
    assert t_w >= t_u


def _frame(n=400, seed=0):
    from cipherqr.provenance import str_sha256
    rng = np.random.default_rng(seed)
    urls = [f"https://d{i % 97}.example.org/p{i}" for i in range(n)]
    return pd.DataFrame({"sample_id": [f"S{i}" for i in range(n)], "source_dataset": "DX", "payload": urls,
                         "harmonized_label": rng.integers(0, 2, n), "payload_sha256": [str_sha256(u) for u in urls],
                         "canonical_url_sha256": [str_sha256(u.lower()) for u in urls],
                         "collection_timestamp": pd.Timestamp("2025-01-01").isoformat()})


def test_contracts_pass_and_fail(tmp_path):
    ok = _frame()
    rep = DC.run_contracts({"ok": (ok, {})}, tmp_path, stop_on_critical=True)
    assert (rep.status != "FAIL").all()
    bad = ok.copy()
    bad.loc[0, "sample_id"] = bad.loc[1, "sample_id"]
    bad.loc[2, "harmonized_label"] = 9
    bad.loc[3, "payload_sha256"] = "XYZ"
    with pytest.raises(RuntimeError):
        DC.run_contracts({"bad": (bad, {})}, tmp_path, stop_on_critical=True)
    rep = pd.read_csv(tmp_path / "01_DATA_LAKE/14_CONTRACTS/contract_report.csv")
    assert set(rep[rep.status == "FAIL"].check) >= {"sample_id_unique", "label_domain", "payload_sha256_format"}


def test_contract_split_disjointness(tmp_path):
    f = _frame(40)
    f["assigned_split"] = ["train", "validation"] * 20
    f["domain_key"] = "same.example"
    rep = DC.run_contracts({"g": (f, {"split_col": "assigned_split"})}, tmp_path, stop_on_critical=False)
    assert rep.set_index("check").loc["split_disjoint_domain_key", "status"] == "FAIL"


def test_n18_cross_source_conflicts(tmp_path):
    a = _frame(200, 0)
    b = a.iloc[:100].copy()
    b["harmonized_label"] = 1 - b["harmonized_label"]
    pairs, conf = DC.cross_source_consistency({"A": a, "B": b}, tmp_path)
    ab = pairs[(pairs.corpus_a == "A") & (pairs.corpus_b == "B")].iloc[0]
    assert ab.shared_urls == 100 and ab.label_conflicts == 100 and ab.conflict_rate == 1.0
    q = pd.read_csv(tmp_path / "01_DATA_LAKE/12_QUARANTINE/n18_label_conflicts.csv")
    assert len(q) == 100 and "payload" not in q.columns


def test_croissant_and_prov(tmp_path):
    (tmp_path / "01_DATA_LAKE/10_PROVENANCE").mkdir(parents=True)
    (tmp_path / "01_DATA_LAKE/10_PROVENANCE/provenance.jsonl").write_text(json.dumps(
        {"event": "file_recorded", "sha256": "a" * 64, "original_filename": "x.parquet", "dataset_id": "D02"}) + "\n")
    f = _frame()
    paths = DC.write_croissant(tmp_path, {"D02:train": f})
    doc = json.loads(paths[0].read_text())
    assert doc["conformsTo"].startswith("http://mlcommons.org/croissant") and doc["cipherqr:measured"]["n_records"] == len(f)
    prov = json.loads(DC.write_prov(tmp_path, "SMOKE").read_text())
    assert any(e.startswith("cq:raw/") for e in prov["entity"]) and prov["activity"]


def test_fusion_weights_prefer_informative_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    good = np.clip(y * 0.7 + rng.normal(0.15, 0.1, 3000), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, 3000)
    w = RW.fusion_weights([good, noise], y)
    assert np.isclose(w.sum(), 1) and w[0] > 0.8


def test_n15_benchmarks_and_violation_flags():
    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(rng.normal(0.25 + 0.5 * y, 0.15), 0, 1)
    test = pd.DataFrame({"source_record_id": [f"h{i}" for i in range(n)], "harmonized_label": y})
    ben = {f"h{i}" for i in np.where(y == 0)[0]}
    ph = [f"h{i}" for i in np.where(y == 1)[0]]
    bench = {"benign": ben, "sets": {"benchmark-100": {"rate": 0.01, "files": [set(ph[:28]), set(ph[28:56])]}}}
    yc = (rng.random(20000) < 0.45).astype(int)
    pc = np.clip(rng.normal(0.25 + 0.5 * yc, 0.15), 0, 1)
    per, summ = RW.n15_base_rate(test, p, pc, yc, bench, n_boot=50)
    assert len(per) == 2 and len(summ) == 1
    assert {"unweighted_fp_violation_rate", "weighted_fp_violation_rate", "ap_lo", "ap_hi"} <= set(summ.columns)


def test_n16_monthly_drift():
    rng = np.random.default_rng(0)
    n = 6000
    months = pd.date_range("2025-01-01", periods=6, freq="MS")
    ts = rng.choice(months, n)
    m = np.searchsorted(months, ts)
    y = rng.integers(0, 2, n)
    p = np.clip(y * (0.7 - 0.1 * m) + rng.normal(0.15 + 0.08 * m, 0.12), 0, 1)
    yr = rng.integers(0, 2, 5000)
    ref = np.clip(yr * 0.7 + rng.normal(0.15, 0.12, 5000), 0, 1)
    df = pd.DataFrame({"collection_timestamp": pd.Series(ts).dt.tz_localize("UTC").astype(str), "harmonized_label": y})
    tab, summ = RW.n16_temporal(df, {"m": p}, ref)
    assert len(tab) == 6 and summ["status"] == "COMPLETED" and summ["spearman_drift_vs_auc"] < 0


def test_n17_brand_split_never_uses_campaign_id():
    df = pd.DataFrame({"template_id": [f"brand:b{i % 20}" if i % 2 else None for i in range(400)],
                       "harmonized_label": [i % 2 for i in range(400)]})
    held, br = RW.n17_brand_split(df, k_holdout=3, top=20)
    assert len(held) == 3 and all(h.startswith("b") for h in held)


def test_pandas3_stratified_cap_keeps_label_column():
    from cipherqr.largescale import _clean_urls
    df = pd.DataFrame({"harmonized_label": [0, 1] * 50, "payload": [f"http://e{i}.example/" for i in range(100)], "payload_type": "URL"})
    out = _clean_urls(df, cap=20)
    assert "harmonized_label" in out.columns and len(out) == 20 and out.harmonized_label.sum() == 10


def test_bibliography_years_and_authors():
    p = ROOT / "00_RESEARCH/references/verified_references.bib"
    if not p.exists():
        pytest.skip("bibliography is built in notebook section 22")
    bib = p.read_text(encoding="utf-8")
    assert ".0}" not in bib.split("year = {")[1][:8]
    assert "author = {Vidas, T. and Owusu, E." in bib


def test_grouped_bootstrap_accepts_missing_group_keys():
    """v1.5 fix for the GPU run: E33 crashed with "'<' not supported between 'NoneType' and 'str'" (non-URL QR payloads
    have no registrable domain)."""
    from cipherqr.stats import _group_index, grouped_bootstrap_ci
    from sklearn.metrics import roc_auc_score
    g = np.array(["a.com", None, "b.com", "a.com", float("nan"), ""], dtype=object)
    members = _group_index(g)
    assert sorted(len(m) for m in members) == [1, 1, 1, 1, 2]
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.1, .9, .2, .8, .3, .7])
    ci = grouped_bootstrap_ci(roc_auc_score, y, p, g, n_iter=50)
    assert ci["n_groups"] == 5 and ci["point"] == 1.0


def test_merge_same_dataset_counts_d13_once():
    from cipherqr.largescale import _merge_same_dataset
    a = pd.DataFrame({"x": [1, 2]})
    b = pd.DataFrame({"x": [3]})
    out = _merge_same_dataset({"D13:test_projected": a, "D13:train_projected": b, "D06:p": a})
    assert set(out) == {"D13:all", "D06:p"} and len(out["D13:all"]) == 3


def test_data_plan_falls_back_to_github_corpus():
    from cipherqr.largescale import data_plan
    d = pd.DataFrame({"x": [1]})
    st = NS(external={"D14:ebbu2017": d, "D13:test_projected": d, "D13:train_projected": d}, df=d)
    plan, dev, ext = data_plan(st)
    assert plan["dev"] == "D14:ebbu2017" and not plan["harness"] and "D13:all" in plan["external_test"]


def test_format_features_and_canonical_view():
    F = RW.format_features(["https://www.Example.com/a/", "example.com/a", "http://x.org:8080/p%20q#f"])
    names = RW.FORMAT_FEATURES
    assert F[0, names.index("has_scheme")] == 1 and F[1, names.index("has_scheme")] == 0
    assert F[0, names.index("www")] == 1 and F[0, names.index("uppercase")] == 1 and F[0, names.index("trailing_slash")] == 1
    assert F[2, names.index("explicit_port")] == 1 and F[2, names.index("fragment")] == 1 and F[2, names.index("percent_encoding")] == 1
    v = RW.canonical_view(["https://www.Example.com/a/", "example.com/a", "HTTP://EXAMPLE.com/a"])
    assert v[0] == v[1] == v[2] == "example.com/a"


def test_multi_source_loco_runs_and_purges_overlap():
    from cipherqr.provenance import str_sha256
    rng = np.random.default_rng(0)

    def corpus(tag, n=1200):
        rows = []
        for i in range(n):
            y = int(rng.random() < 0.5)
            u = (f"http://{tag}login{i % 150}.xyz/verify{i}" if y else f"https://www.{tag}site{i % 150}.org/page{i}")
            rows.append({"payload": u, "harmonized_label": y, "canonical_url_sha256": str_sha256(u.lower()), "domain_key": u.split("/")[2]})
        d = pd.DataFrame(rows)
        d["part"] = np.where(np.arange(n) % 150 < 105, "train", "test")
        return d
    res = RW.multi_source_loco({"A": corpus("a"), "B": corpus("b"), "C": corpus("c")}, "canonical", 1e-5, n_boot=20)
    assert {"pooled", "single:A", "loco:A"} <= set(res.model)
    s = RW.n20_summary(res, "A")
    assert s["status"] == "COMPLETED" and s["n_corpora"] == 2


def test_red_flag_audit_flags_perfect_scores(tmp_path):
    d = tmp_path / "07_RESULTS" / "x"
    d.mkdir(parents=True)
    pd.DataFrame({"model": ["a", "b"], "auc": [1.0, 0.93]}).to_csv(d / "model_results.csv", index=False)
    pd.DataFrame({"probe": ["length-only"], "auc": [0.9995]}).to_csv(d / "length_shortcut.csv", index=False)
    pd.DataFrame({"n_train": [1000, 5000], "train_auc": [1.0, 0.9952], "val_auc": [0.98, 0.99]}).to_csv(d / "oc_learning_curve.csv", index=False)
    out = RW.red_flag_audit(tmp_path)
    assert len(out) == 3
    assert out.set_index("file").loc["07_RESULTS/x/oc_learning_curve.csv", "kind"].startswith("training-set")
    assert out.set_index("file").loc["07_RESULTS/x/model_results.csv", "kind"].startswith("MODEL")
    assert out.set_index("file").loc["07_RESULTS/x/length_shortcut.csv", "kind"].startswith("intended")


def test_malformed_authority_does_not_abort_a_corpus(tmp_path):
    """v1.5 regression: one PhreshPhish-train URL with a bracketed authority made urlsplit raise and dropped all 300k rows."""
    from cipherqr import harmonize
    from cipherqr import urlutils as U
    bad = ["https://npaiaajvaxrjmmhagh.com∕[-randomstring1-]∕x", "http://[evil.example]/login", "http://a.example:99999/x",
           "http://b.example:port/x"]
    for u in bad:
        assert U.canonicalize(u).startswith("http://")
        assert isinstance(U.registrable_domain(u), str) and U.lexical_features(u).shape == (34,)
    assert U.registrable_domain("http://[evil-login.com]/login") == "evil-login.com"
    assert U.canonicalize("https://WWW.Example.com:443/a/") == "http://example.com/a"
    p = tmp_path / "phreshphish_train_features.csv"
    pd.DataFrame({"url": bad + ["https://ok.example/a", "http://shop.example/b"], "label": [1, 1, 0, 0, 1, 0]}).to_csv(p, index=False)
    d = harmonize.load_url_table(p, "D02")
    assert len(d) == 6 and set(d.harmonized_label) == {0, 1}


def test_red_flag_audit_explains_format_shortcut_corpora(tmp_path):
    rw = tmp_path / "07_RESULTS" / "real_world"
    rw.mkdir(parents=True)
    pd.DataFrame({"corpus": ["D06", "D02"], "format_only_auc": [0.990, 0.78]}).to_csv(rw / "n19_format_probe.csv", index=False)
    pd.DataFrame({"test_corpus": ["D06", "D02", "D06"], "model": ["single:D06", "single:D02", "loco:D02"],
                  "in_distribution": [True, True, False], "auc": [0.9997, 0.9993, 0.9991]}).to_csv(rw / "n20_loco.csv", index=False)
    out = RW.red_flag_audit(tmp_path).sort_values("row")
    assert out.kind.tolist()[0].startswith("in-corpus score of a corpus with a format shortcut")
    assert out.kind.tolist()[1].startswith("MODEL") and out.kind.tolist()[2].startswith("MODEL")


def test_related_work_table_builds_missing_literature_matrix(tmp_path):
    """v1.5: section 21c makes T38 before section 22 builds the literature matrix."""
    import shutil
    from cipherqr import figures_v14 as F
    lit = tmp_path / "00_RESEARCH" / "literature"
    lit.mkdir(parents=True)
    shutil.copy(ROOT / "00_RESEARCH/literature/build_literature.py", lit / "build_literature.py")
    (tmp_path / "00_RESEARCH" / "references").mkdir(parents=True)
    t38 = F.related_work_table(tmp_path)
    assert (lit / "literature_review.csv").exists() and len(t38) >= 5
    assert t38.iloc[-1]["Work"].startswith("CIPHER-QR")


def test_discover_local_files_matches_names_and_dedupes(tmp_path):
    from cipherqr import acquisition as A
    inbox, dl = tmp_path / "DATA_INBOX", tmp_path / "Downloads"
    inbox.mkdir()
    dl.mkdir()
    (inbox / "40353503-Excel_All_Features.csv").write_text("file_path,label\nx,1\n")
    (dl / "Excel_All_Features (1).csv").write_text("file_path,label\nx,1\n")
    (dl / "phreshphish_features.csv").write_text("url,label\nhttp://a.example/,1\n")
    (dl / "phreshphish_test_features.csv").write_text("url,label\nhttp://b.example/,0\n")
    (dl / "phiusiil_phishing_url_dataset.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (dl / "holiday_photos.csv").write_text("a\n1\n")
    found = A.discover_local_files([inbox, dl])
    assert [p.name for p in found["D01"]] == ["40353503-Excel_All_Features.csv"]
    assert sorted(p.name for p in found["D02"]) == ["phreshphish_features.csv", "phreshphish_test_features.csv"]
    assert [p.name for p in found["D06"]] == ["phiusiil_phishing_url_dataset.zip"]
    assert "holiday_photos.csv" not in {p.name for v in found.values() for p in v}


def test_benchmark_selection_keeps_numeric_order_and_cap():
    from cipherqr import acquisition as A
    files = ["benchmark/benign.txt", "benchmark/phish.txt", "benchmark/benchmark-005/10.txt", "benchmark/benchmark-005/2.txt",
             "benchmark/benchmark-005/1.txt", "benchmark/benchmark-010/0.txt", "README.md", "data/train-0.parquet"]
    got = A.select_benchmark_files(files, "benchmark", per_rate=2)
    assert got == ["benchmark/benign.txt", "benchmark/phish.txt", "benchmark/benchmark-005/1.txt", "benchmark/benchmark-005/2.txt",
                   "benchmark/benchmark-010/0.txt"]
    assert len(A.select_benchmark_files(files, "benchmark", None)) == 6


def test_acquire_withdrawn_local_and_network_fallback(tmp_path, monkeypatch):
    import zipfile
    from cipherqr import acquisition as A

    def boom(*a, **k):
        raise ConnectionError("source unreachable")
    monkeypatch.setitem(A.METHODS, "http", boom)
    z = tmp_path / "phiusiil_phishing_url_dataset.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("PhiUSIIL_Phishing_URL_Dataset.csv", "URL,label\nhttp://a.example/,1\n")
    from cipherqr.config import init_project
    init_project(tmp_path / "proj", "SMOKE")
    st = A.acquire(tmp_path / "proj", ids=["D06", "D07", "D01"], local_files={"D06": [z]}, second_pass_wait=0)
    assert st["D06"].startswith("COMPLETED_FROM_LOCAL (network failed: ConnectionError")
    assert st["D07"].startswith("WITHDRAWN")
    assert st["D01"].startswith("SKIPPED")
    off = A.acquire(tmp_path / "proj", ids=["D06"], allow_network=False, local_files={"D06": [z]}, second_pass_wait=0)
    assert off["D06"].startswith("COMPLETED_FROM_LOCAL")
    assert any((tmp_path / "proj/01_DATA_LAKE/01_RAW_IMMUTABLE/PHIUSIIL").rglob("PhiUSIIL_Phishing_URL_Dataset.csv")) or \
        any((tmp_path / "proj/01_DATA_LAKE/01_RAW_IMMUTABLE").rglob("PhiUSIIL_Phishing_URL_Dataset.csv"))


def _attachment_table(n=1200, shortcut=True, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    if shortcut:
        paths = np.where(y == 0, "/d/BenignGenerated/Generated_benign/b.xlsx", "/d/Malicious_Collected/m.xls")
        rows = np.where(y == 0, rng.integers(1500, 3000, n), rng.integers(5, 80, n))
    else:
        paths = np.where(y == 0, "/d/Collected/benign/b.xlsx", "/d/Collected/malicious/m.xlsx")
        rows = rng.integers(5, 3000, n)
    return pd.DataFrame({"file_path": paths, "file_size": rows * 50 + rng.integers(0, 999, n), "max_rows": rows,
                         "total_cells": rows * rng.integers(3, 9, n), "macro_count": rng.integers(0, 3, n),
                         "has_macro": rng.integers(0, 2, n), "entropy_of_text": rng.random(n) + 0.1 * y, "label": y})


def test_n21_flags_a_generated_class_and_passes_a_clean_table():
    from cipherqr import attachments as AT
    pr, co, su = AT.audit_table(_attachment_table(shortcut=True), "Excel", n_boot=20)
    assert su["status"] == "COMPLETED" and su["generated_share_by_class"]["benign"] == 1.0
    assert su["test_auc_size_shape_only"] >= 0.95 and su["verdict"].startswith("SUPPORTED") and not su["usable_for_detection_claims"]
    assert abs(su["test_auc_permuted_labels"] - 0.5) < 0.1
    pr2, co2, su2 = AT.audit_table(_attachment_table(shortcut=False), "Excel", n_boot=20)
    assert su2["verdict"].startswith("NOT_SUPPORTED") and su2["usable_for_detection_claims"]
