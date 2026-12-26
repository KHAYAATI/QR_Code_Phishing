"""pytest suite: integrity, safety, schemas, leakage, CF integrity, decoding, missing modality, selective rules,
acquisition stopping, metrics/statistics, figures. Run:  pytest -q 11_TESTS"""
import io
import json
import pickle
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_SRC"))

from cipherqr import acquisition_policy as AP
from cipherqr import cfbench, decoders as D, extras, features as FE, leakage, metrics as MT, selective as SEL, stats as ST
from cipherqr.harmonize import SAMPLE_COLUMNS, _finalize
from cipherqr.provenance import ProvenanceStore, UnsafeArchive, file_hash, safe_extract, safe_load_numpy_pickle
from cipherqr.qrrender import RenderConfig, make_qr, render, to_model_input, trad_matrix_to_dark
from cipherqr.urlutils import canonicalize, lexical_features, payload_type, registrable_domain, LEXICAL_FEATURE_NAMES

INERT = ["http://login-verify.example.invalid/acct?id=1", "https://shop.example.com/a/b/", "www.example.org/x",
         "WIFI:T:WPA;S:lab;P:x;;", "tel:+10000000000"]


def test_sha256_streaming(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"cipher-qr" * 100000)
    import hashlib
    assert file_hash(p) == hashlib.sha256(p.read_bytes()).hexdigest()


def test_publisher_checksum_mismatch_raises(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    store = ProvenanceStore(tmp_path)
    ds = {"dataset_id": "DX", "name": "x"}
    rec = store.record_file(p, ds, upstream=file_hash(p, "md5"), upstream_algo="md5")
    assert rec["checksum_verification_status"] == "PUBLISHER_VERIFIED"
    with pytest.raises(ValueError):
        store.record_file(p, ds, upstream="0" * 32, upstream_algo="md5")


def test_zip_traversal_rejected(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../../escape.txt", "x")
    with pytest.raises(UnsafeArchive):
        safe_extract(z, tmp_path / "out")


def test_tar_symlink_rejected(tmp_path):
    t = tmp_path / "evil.tar"
    with tarfile.open(t, "w") as f:
        ti = tarfile.TarInfo("link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        f.addfile(ti)
    with pytest.raises(UnsafeArchive):
        safe_extract(t, tmp_path / "out")


def test_safe_unpickler_blocks_code(tmp_path):
    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        safe_load_numpy_pickle(p)
    q = tmp_path / "ok.pkl"
    q.write_bytes(pickle.dumps(np.arange(6).reshape(2, 3)))
    assert safe_load_numpy_pickle(q).shape == (2, 3)


def test_no_network_calls_in_payload_path():
    """No module that touches payloads may import an HTTP client."""
    for mod in ["urlutils.py", "decoders.py", "features.py", "evidence_graph.py", "harmonize.py", "cfbench.py"]:
        src = (ROOT / "03_SRC/cipherqr" / mod).read_text()
        assert "import requests" not in src and "urllib.request" not in src and "socket" not in src, mod


def test_canonicalisation_and_domain():
    assert canonicalize("HTTP://WWW.Example.com//a//b/?b=2&a=1") == "http://example.com/a/b?a=1&b=2"
    assert registrable_domain("http://a.b.example.co.uk/x") == "example.co.uk"
    assert len(lexical_features(INERT[0])) == len(LEXICAL_FEATURE_NAMES)


def test_port_urls_keep_domain():
    assert registrable_domain("www.listhost.net:81/guest/x") == "listhost.net"
    assert payload_type("listhost.net:81/x") == "URL"


def test_overlap_ignores_empty_keys():
    df = _toy_frame(4)
    df["domain_key"] = ["", "", "a.com", "b.com"]
    df["assigned_split"] = ["train", "test_internal", "train", "test_internal"]
    om = leakage.overlap_matrix(df, keys=("domain_key",))
    assert om.n_overlap.sum() == 0


def test_payload_types_non_url_not_phishing():
    assert [payload_type(p) for p in INERT] == ["URL", "URL", "URL", "WIFI", "TEL"]
    assert extras.route_payload("WIFI") == "UNSUPPORTED_PAYLOAD"
    assert extras.route_payload("EMPTY") == "NO_PAYLOAD"


@pytest.fixture(scope="module")
def decs():
    d = D.available_decoders()
    assert d, "at least one decoder must be available"
    return d


def test_qr_roundtrip_all_generators(decs):
    for gen in ("segno", "qrcode"):
        for ecc in "LMQH":
            mat, img = make_qr(INERT[0], RenderConfig(generator=gen, error=ecc))
            r = D.run_all(img, decs[:1])
            assert r[0].success and r[0].payload == INERT[0]


def test_decoder_standard_outputs(decs):
    _, img = make_qr(INERT[1], RenderConfig())
    for r in D.run_all(img, decs):
        d = r.to_dict()
        for k in ("decoder_id", "success", "payload", "payload_type", "latency_ms", "bbox", "error"):
            assert k in d


def test_decoder_failure_and_disagreement_handled(decs):
    blank = np.full((200, 200, 3), 255, np.uint8)
    f = D.reliability_features(D.run_all(blank, decs), blank)
    assert f["n_success"] == 0 and f["consensus_payload"] is None and f["agreement"] == 0
    fake = [D.DecodeResult("a", True, "x", "TEXT", 1), D.DecodeResult("b", True, "y", "TEXT", 1)]
    assert D.reliability_features(fake)["disagreement"] == 1


def test_trad_polarity():
    m = np.ones((21, 21), np.int16)
    m[0:7, 0:7] = 0
    assert trad_matrix_to_dark(m)[0, 0] and not trad_matrix_to_dark(m)[10, 10]


def test_model_input_shape():
    _, img = make_qr(INERT[0], RenderConfig(module_px=3, border=1, fg=(20, 40, 120)))
    x = to_model_input(img)
    assert x.shape == (64, 64) and 0 <= x.min() and x.max() <= 1


def test_corruptions_label_independent():
    _, img = make_qr(INERT[0], RenderConfig())
    for k in extras.CORRUPTIONS:
        a, b = extras.corrupt(img, k, 3, seed=1), extras.corrupt(img, k, 3, seed=1)
        assert np.array_equal(a, b) and a.shape == img.shape


def _toy_frame(n=200):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        dom = f"site{i % 60}.com"
        rows.append({"sample_id": f"T-{i}", "source_dataset": "TOY", "source_record_id": i, "payload": f"http://{dom}/p{i % 150}",
                     "payload_type": "URL", "harmonized_label": int(i % 60 < 30), "image_sha256": f"h{i}", "transformation_id": "identity"})
    return _finalize(pd.DataFrame(rows))


def test_schema_complete():
    df = _toy_frame(20)
    assert list(df.columns) == SAMPLE_COLUMNS


def test_grouped_split_has_no_overlap():
    df = _toy_frame()
    split, g = leakage.grouped_split(df, seed=0)
    df["assigned_split"] = split.values
    om = leakage.assert_no_leakage(df)
    assert om.n_overlap.sum() == 0
    assert set(df.assigned_split) <= set(leakage.SPLITS) and df.assigned_split.nunique() >= 3


def test_leakage_assertion_fires():
    df = _toy_frame()
    df["assigned_split"] = np.where(np.arange(len(df)) % 7 < 3, "train", "test_internal")
    with pytest.raises(AssertionError):
        leakage.assert_no_leakage(df)


def test_label_conflict_duplicates_removed():
    df = _toy_frame(10)
    df = pd.concat([df, df.iloc[[0]].assign(sample_id="dup", harmonized_label=1 - df.harmonized_label.iloc[0])])
    clean, removed = leakage.resolve_duplicates(df)
    assert "label_conflict" in set(removed.removal_reason)
    assert clean.payload_sha256.is_unique


def test_counterfactual_parent_child_integrity(decs):
    df = _toy_frame(12)
    df["assigned_split"] = ["train"] * 6 + ["test_internal"] * 6
    man, imgs = cfbench.build_twins(df, decs[:1], n_variants=2)
    sp = man[man.pair_type.eq("semantic_preserving")]
    par = df.set_index("sample_id")
    assert (sp.assigned_split.values == par.loc[sp.parent_sample_id, "assigned_split"].values).all()
    assert (sp.harmonized_label.values == par.loc[sp.parent_sample_id, "harmonized_label"].values).all()
    sc = man[man.pair_type.eq("semantic_changing")]
    assert len(sc) == 0 or sc.assigned_split.notna().all()
    assert "payload" not in cfbench.releasable_manifest(man).columns
    assert [c.id() for c in cfbench.sample_configs("u", 3)] == [c.id() for c in cfbench.sample_configs("u", 3)]


def test_alignment_table_iso():
    assert FE.ALIGN[2] == [6, 18] and FE.ALIGN[13] == [6, 34, 62] and FE.ALIGN[40][-1] == 170 and len(FE.ALIGN) == 40


def test_all_evidence_missing_abstains():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * .7 + rng.normal(.15, .15, 400), 0, 1)
    eng = SEL.SelectiveEngine("crc", 0.02, 0.05).fit(p, y)
    d = eng.decide(p, np.zeros((400, 4)))
    assert (d == "ABSTAIN").all()


def test_crc_threshold_monotone_and_safe():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * .6 + rng.normal(.2, .2, 2000), 0, 1)
    t1 = SEL.crc_threshold(p, y, 0.01, "allow")
    t2 = SEL.crc_threshold(p, y, 0.05, "allow")
    assert t1 <= t2
    assert np.mean((y == 1) & (p < t1)) <= 0.01 + 1e-9


def test_crossed_thresholds_resolve_toward_block():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 600)
    p = rng.random(600)
    eng = SEL.SelectiveEngine("crc", 0.2, 0.2, calibrator="none").fit(p, y)
    assert eng.t_allow <= eng.t_block


def test_temperature_scaling_improves_nll():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 3000)
    logit = (2 * y - 1) * 1.0 + rng.normal(0, 1, 3000)
    p_over = 1 / (1 + np.exp(-4 * logit))
    ts = SEL.TemperatureScaler().fit(p_over, y)
    assert MT.calibration(y, ts.transform(p_over))["nll"] < MT.calibration(y, p_over)["nll"]


def test_acquisition_stops_and_respects_budget():
    n = 50
    rng = np.random.default_rng(0)
    P = {AP.state_key(s): rng.random(n) for s in AP.all_states()}
    av = np.ones((n, 3), int)
    av[:, 2] = 0
    costs = {"decode_payload": .1, "visual_model": .2, "context_ocr": 1.0}
    res = AP.FixedOrder().run(P, av, costs, budget=0.15)
    assert (res["cost"] <= 0.15 + 1e-12).all()
    res = AP.FixedOrder().run(P, av, costs)
    assert all("context_ocr" not in t for t in res["traces"])
    assert all(len(t) <= 3 for t in res["traces"])


def test_bayes_decision_three_way():
    d = AP.bayes_decision(np.array([0.001, 0.5, 0.99]))
    assert list(d) == [0, 2, 1]


def test_metrics_and_threshold_from_dev():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = np.clip(y * .5 + rng.random(1000) * .5, 0, 1)
    thr = MT.threshold_at_fpr(y, p, 0.01)
    assert MT.classification(y, p, thr)["fpr"] <= 0.011
    c = MT.counterfactual_instability(p, p)
    assert c["CIS"] == 0 and c["flip_rate"] == 0
    assert 0 <= MT.aurc(y, p) <= 1


def test_grouped_bootstrap_uses_groups():
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    p = np.r_[np.full(50, .2), np.full(50, .8)]
    g = np.repeat(np.arange(10), 10)
    ci = ST.grouped_bootstrap_ci(lambda a, b: float(np.mean((b > .5) == a)), y, p, g, n_iter=50)
    assert ci["n_groups"] == 10


def test_holm_and_mcnemar():
    h = ST.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["b"] >= h["c"]
    y = np.array([1, 0, 1, 0, 1])
    assert ST.mcnemar(y, y, y)["p"] == 1.0


def test_delong_equal_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    assert ST.delong(y, p, p)["p"] > 0.99


def test_ciml_forward_with_missing_modalities():
    import torch
    from cipherqr.invariant import CIPHERNet
    net = CIPHERNet(meta_dim=8, rel_dim=len(D.REL_VEC_KEYS))
    b = {"img": torch.rand(4, 1, 64, 64), "chars": torch.randint(0, 90, (4, 200)), "ctx": torch.zeros(4, 512),
         "meta": torch.zeros(4, 8), "rel": torch.zeros(4, len(D.REL_VEC_KEYS)), "mask": torch.zeros(4, 4)}
    out = net(b, return_all=True)
    assert out["logit"].shape == (4,) and torch.all(out["h_risk"] == 0)


def test_figures_never_fabricate(tmp_path):
    from cipherqr import figures

    class Fake:
        pass
    st = Fake()
    st.cfg = Fake()
    st.cfg.root = tmp_path
    st.results = {}
    st.y, st.idx = np.zeros(3), {"test_internal": np.arange(3)}
    made = figures.make_all(st)
    diagrams = {"F01_global_architecture", "F02_research_methodology", "F03_data_lake_architecture", "F09_causal_hypothesis",
                "F14_ciphernet_architecture", "F15_evidence_graph"}
    assert all(str(v).startswith("NOT_RUN") for k, v in made.items() if k not in diagrams)
    assert all(not str(made[k]).startswith("NOT_RUN") for k in diagrams)


def test_novelty_plugin_api():
    from cipherqr import plugins
    assert {"N7", "N8", "N9"} <= set(plugins.NOVELTY_PLUGINS)

    @plugins.novelty("NTEST", "test idea", gap="g", hypothesis="h", reject_if="r", decide=lambda r: r["x"] > 0)
    def f(st):
        return {"x": 1}
    assert plugins.NOVELTY_PLUGINS["NTEST"]["fn"](None) == {"x": 1}
    del plugins.NOVELTY_PLUGINS["NTEST"]


def test_text_io_is_explicit_utf8():
    """Windows defaults to cp1252: every text read/write in the package and scripts must pass encoding='utf-8'."""
    import ast
    files = list((ROOT / "03_SRC/cipherqr").glob("*.py")) + [ROOT / f for f in ("run_pipeline.py", "generate_paper_assets.py", "validate_project.py")]
    bad = []
    for f in files:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in ("write_text", "read_text") or (isinstance(fn, ast.Name) and fn.id == "open"):
                    modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)]
                    if any("b" in str(m) for m in modes):
                        continue
                    if not any(k.arg == "encoding" for k in node.keywords):
                        bad.append(f"{f.name}:{node.lineno}")
    assert not bad, bad


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA GPU on this machine")
def test_gpu_training_and_xai_paths():
    import torch
    from cipherqr.invariant import CIPHERNet, predict_ciml, risk_embedding, train_ciml
    from cipherqr.models import Head, VisualCNN, predict_torch, train_torch
    dev = "cuda"
    rng = np.random.default_rng(0)
    X = rng.random((64, 1, 64, 64)).astype(np.float32)
    y = rng.integers(0, 2, 64).astype(np.float32)
    m, _ = train_torch(Head(VisualCNN()), X, y, X, y, epochs=1, device=dev)
    assert predict_torch(m, X, device=dev).shape == (64,)
    x = torch.tensor(X[:4], device=next(m.parameters()).device, requires_grad=True)
    torch.sigmoid(m(x)).sum().backward()
    assert x.grad is not None
    d = {"img": X, "chars": rng.integers(0, 90, (64, 200)), "ctx": np.zeros((64, 512), np.float32), "meta": np.zeros((64, 8), np.float32),
         "rel": np.zeros((64, len(D.REL_VEC_KEYS)), np.float32), "mask": np.ones((64, 4), np.float32), "y": y,
         "rel_target": np.ones(64, np.float32), "group": rng.integers(0, 4, 64)}
    pairs = {"img_a": X[:16], "img_b": X[16:32], "chars": d["chars"][:16]}
    net, _ = train_ciml(d, d, cf_pairs=pairs, epochs=1, device=dev, group_dro=True)
    assert predict_ciml(net, d, dev).shape == (64,)
    assert risk_embedding(net, X[:8], dev).shape[0] == 8


def test_parallel_memmap_render_is_uint8_and_label_independent(tmp_path):
    from cipherqr.parallel import render_to_memmap
    urls = ["https://example.org/a", "https://example.org/bb", "https://example.net/c?q=1"]
    mm, ok, meta = render_to_memmap(urls, tmp_path / "x.npy", 1, salt="t", heldout=False)
    assert mm.dtype == np.uint8 and mm.shape == (3, 1, 64, 64) and ok.all()
    mm2, _, meta2 = render_to_memmap(list(reversed(urls)), tmp_path / "y.npy", 1, salt="t", heldout=False)
    assert meta[0] == meta2[2]
    assert np.array_equal(np.asarray(mm[0]), np.asarray(mm2[2]))


def test_rows_view_and_novel_classification():
    from cipherqr.largescale import Rows
    from cipherqr.novelty import REGISTRY, novel_class
    a = np.arange(20).reshape(10, 2)
    r = Rows(a, [3, 1])
    assert len(r) == 2 and r.shape == (2, 2) and r[0].tolist() == [6, 7]
    assert all(novel_class(x[-1]).startswith("Novel") for x in REGISTRY)
    assert any(x[0] == "C18" for x in REGISTRY)


def test_no_encoding_on_binary_open():
    """Regression (Windows run 2026-12-14): open(..., 'wb', encoding=...) raised ValueError in every HTTP download."""
    import ast
    from pathlib import Path
    bad = []
    root = Path(__file__).resolve().parents[1]
    files = [f for d in ("03_SRC", "11_TESTS", "00_RESEARCH") for f in (root / d).rglob("*.py")] + list(root.glob("*.py"))
    for f in files:
        if "site-packages" in str(f) or ".venv" in str(f):
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "open" and any(k.arg == "encoding" for k in n.keywords):
                modes = [a.value for a in n.args[1:2] if isinstance(a, ast.Constant)] + [k.value.value for k in n.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
                non_literal = len(n.args) > 1 and not isinstance(n.args[1], ast.Constant)
                if any("b" in str(m) for m in modes) or non_literal:
                    bad.append(f"{f.name}:{n.lineno}")
    assert not bad, bad


def test_safe_extract_accepts_normal_members_rejects_traversal(tmp_path):
    """Regression (Windows run 2026-12-14): the containment test used '/' and rejected every member on Windows."""
    import zipfile
    from cipherqr.provenance import UnsafeArchive, _check_member, safe_extract
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as w:
        w.writestr("qr_codes_29.pickle", b"x")
        w.writestr("sub/dir/f.bin", b"y")
    assert sorted(safe_extract(z, tmp_path / "out")) == ["qr_codes_29.pickle", "sub/dir/f.bin"]
    for evil in ("../evil.txt", "/etc/passwd", "a/../../evil", "..\\evil.txt", "C:\\evil.txt"):
        try:
            _check_member(tmp_path / "out", evil)
            raise AssertionError(evil)
        except UnsafeArchive:
            pass


def test_ltt_controls_conditional_risk_and_crc_controls_per_scan():
    """N11 validity on synthetic exchangeable data (200 repetitions)."""
    from cipherqr.metrics import selective_decisions
    from cipherqr.selective import SelectiveEngine
    rng = np.random.default_rng(1)

    def draw(n):
        y = rng.integers(0, 2, n)
        return 1 / (1 + np.exp(-rng.normal(2 * y - 1, 1.0))), y
    viol, per_scan = [], []
    for _ in range(100):
        pc, yc = draw(3000)
        pt, yt = draw(3000)
        s_l = selective_decisions(yt, SelectiveEngine("ltt", 0.05, 0.05).fit(pc, yc).decide(pt))
        s_c = selective_decisions(yt, SelectiveEngine("crc", 0.05, 0.05).fit(pc, yc).decide(pt))
        viol.append(s_l["n_allow"] > 0 and s_l["fn_among_allowed"] > 0.05)
        per_scan.append(s_c["missed_phish_per_scan"])
    assert np.mean(viol) <= 0.15
    assert np.mean(per_scan) <= 0.055


def test_shift_gate_validity_and_power():
    from cipherqr.selective import ShiftGate
    rng = np.random.default_rng(0)
    g = ShiftGate(0.01).fit(rng.normal(size=(3000, 8)))
    assert (g.pvalue(rng.normal(size=(5000, 8))) < 0.01).mean() <= 0.02
    assert (g.pvalue(rng.normal(1.5, 1, size=(2000, 8))) < 0.01).mean() >= 0.5
    d = g.apply(np.array(["ALLOW"] * 3, dtype=object), np.vstack([np.zeros(8), np.full(8, 10.0), np.zeros(8)]))
    assert list(d) == ["ALLOW", "ABSTAIN", "ALLOW"]


def test_version_padding():
    from cipherqr.parallel import render_chunk
    _, ok, meta = render_chunk(["https://a.co/x", "https://example.org/" + "p" * 120], pad_version=8)
    assert ok.all() and meta[0][3] == 8 and meta[1][3] >= 8


def test_score_shift_alarm():
    from cipherqr.selective import score_shift_alarm
    rng = np.random.default_rng(0)
    cal = rng.beta(2, 2, 2000)
    assert score_shift_alarm(rng.beta(2, 2, 4000), cal).mean() <= 0.1
    assert score_shift_alarm(rng.beta(8, 1, 1000), cal).mean() == 1.0


def test_group_calibrated_alarm_tolerates_between_group_variation():
    """Calibration and test contain different groups: the group-resampled null tolerates that benign difference while a
    real score shift still alarms."""
    from cipherqr.selective import score_shift_alarm
    rng = np.random.default_rng(3)

    def groups(n_groups, size, sd=0.2, shift=0.0):
        p = [np.clip(rng.beta(2, 2, size) + rng.normal(0, sd) + shift, 0, 1) for _ in range(n_groups)]
        return np.concatenate(p), np.repeat(np.arange(n_groups), size)
    false, hit = [], []
    for _ in range(10):
        ref, gref = groups(40, 50)
        test, _ = groups(20, 50)
        rng.shuffle(test)
        false.append(score_shift_alarm(test, ref, groups_ref=gref).mean())
        hit.append(score_shift_alarm(groups(20, 50, shift=0.4)[0], ref, groups_ref=gref).mean())
    assert np.mean(false) <= 0.1 and np.mean(hit) >= 0.8
