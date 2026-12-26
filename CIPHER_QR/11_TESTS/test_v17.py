"""v1.7 regression tests — the problems found in the user's GPU run of 2026-12-16 (Windows 10, Quadro P6000)."""
import json

import numpy as np
import pandas as pd

from cipherqr import harmonize
from cipherqr import realworld as RW
from cipherqr import selective as SEL


def _csv(p, df):
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def test_pick_url_tables_prefers_data_over_annotation_files(tmp_path):
    """GPU run: the first two CSVs of PhishVN in path order were adjudicated.csv / annotator_A.csv (no 'label' column), so
    D05 was downloaded but never evaluated."""
    base = tmp_path / "PHISHVN_URL"
    _csv(base / "annotation/adjudicated.csv", pd.DataFrame({"vid": [1, 2], "url": ["http://a.vn/x", "http://b.vn"],
                                                           "final_verdict": ["phishing", "legitimate"], "final_evidence": ["", ""],
                                                           "rationale": ["", ""]}))
    _csv(base / "annotation/annotator_A.csv", pd.DataFrame({"vid": [1, 2], "url": ["http://a.vn/x", "http://b.vn"],
                                                           "verdict": ["phishing", "legitimate"], "evidence": ["", ""]}))
    _csv(base / "data/phishvn_urls.csv", pd.DataFrame({"url": [f"http://s{i}.vn/p" for i in range(30)],
                                                      "label": ["phishing", "legitimate"] * 15, "tier": ["gold"] * 30}))
    (base / "scripts").mkdir(parents=True)
    (base / "scripts/scrape_vn_phishing.py").write_text("print('third-party')\n")
    files, cands = harmonize.pick_url_tables(base, "*.csv", k=2)
    assert [f.name for f in files] == ["phishvn_urls.csv"]
    assert {c["file"] for c in cands} == {"adjudicated.csv", "annotator_A.csv", "phishvn_urls.csv"}
    assert {c["file"]: c["annotation_table"] for c in cands}["adjudicated.csv"]


def test_d05_annotation_only_uses_adjudicated_and_maps_verdicts(tmp_path, capsys):
    base = tmp_path / "PHISHVN_URL"
    _csv(base / "adjudicated.csv", pd.DataFrame({"vid": range(5), "url": [f"http://v{i}.vn/a" for i in range(5)],
                                                 "final_verdict": ["phishing", "legitimate", "Benign", "suspicious", "malicious"],
                                                 "final_evidence": [""] * 5, "rationale": [""] * 5}))
    _csv(base / "annotator_A.csv", pd.DataFrame({"vid": range(9), "url": [f"http://v{i}.vn/a" for i in range(9)],
                                                 "verdict": ["phishing"] * 9, "evidence": [""] * 9}))
    files, _ = harmonize.pick_url_tables(base, "*.csv")
    assert [f.name for f in files] == ["adjudicated.csv"]
    d = harmonize.load_url_table(files[0], "D05")
    assert d.harmonized_label.tolist() == [1, 0, 0, 4, 1]
    assert "outside the registry map" in capsys.readouterr().out


def test_permutation_rule_uses_an_interval_not_a_point():
    rng = np.random.default_rng(0)
    clean = 0.5 + rng.normal(0, 0.1, 40)
    assert RW.perm_passes(clean)
    assert not RW.perm_passes(clean[:5])
    assert not RW.perm_passes(clean + 0.1)
    m, h = RW.perm_ci(clean)
    assert h <= 0.05 and m - h <= 0.5 <= m + h
    first5 = np.array([0.531, 0.532, 0.687, 0.567, 0.443])
    assert abs(first5.mean() - 0.5) > 0.03


def test_permutation_sanity_runs_until_precise_and_reports_p():
    rng = np.random.default_rng(1)
    toks = ["login", "verify", "account", "secure", "shop", "news", "blog", "home", "bank", "update"]
    urls = [f"http://{rng.choice(toks)}{rng.integers(100)}.example/{rng.choice(toks)}" for _ in range(600)]
    y = np.array([int(any(t in u for t in ("login", "verify", "bank"))) for u in urls])
    m = RW.HashedCharLR(n_features=2 ** 16)
    X = m.transform(urls)
    tr, va = np.arange(400), np.arange(400, 600)
    real = RW.auc(y[va], RW.HashedCharLR(n_features=2 ** 16).fit(None, y[tr], X=X[tr]).predict_proba(X=X[va]))
    out = RW.permutation_sanity(X[tr], y[tr], X[va], y[va], 1e-4, n=400, n_perm=40, max_perm=120, real_val_auc=real)
    assert out["n_perm"] >= 40 and len(out["values"]) == out["n_perm"]
    assert out["ci99_lo"] < out["ci99_hi"] and "passes" in out
    assert 0 < out["permutation_test_p"] <= 1 and real > 0.9


def _temporal(n_days=75, per_day=120, pos_rate=None, drift=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2025-09-08", tz="UTC")
    for d in range(n_days):
        q = pos_rate(d / n_days) if pos_rate else 0.5
        y = (rng.random(per_day) < q).astype(int)
        f = drift(d / n_days) if drift else 0.0
        s = np.where(y == 1, rng.beta(6 - 3 * f, 2 + f, per_day), rng.beta(2 + f, 6 - 3 * f, per_day))
        rows.append(pd.DataFrame({"collection_timestamp": t0 + pd.Timedelta(days=d), "harmonized_label": y, "s": s}))
    df = pd.concat(rows, ignore_index=True)
    yr = (rng.random(20000) < 0.45).astype(int)
    pr = np.where(yr == 1, rng.beta(6, 2, len(yr)), rng.beta(2, 6, len(yr)))
    return df, pr, yr


def test_n16_uses_weeks_when_months_are_too_few_and_separates_label_shift():
    """GPU run: three months only -> no correlation (paper printed [NOT RUN]); and the raw KS statistic followed the base rate
    (0.13 / 0.47 / 0.90 phishing per month), not the AUC."""
    df, pr, yr = _temporal(pos_rate=lambda f: 0.5 + 0.45 * f)
    tab, summ = RW.n16_temporal(df, {"m": df.s.values}, pr, y_ref=yr, min_n=200)
    assert summ["bin"] == "week" and summ["n_bins"] >= 10 and summ["n_months"] == 3 and summ["bins_available"]["M"] == 3
    assert summ["spearman_raw_drift_vs_pos_rate"] > 0.8
    assert tab.ks_drift.max() > 0.25 and tab.ks_drift_adjusted.max() < 0.08
    assert summ["prior_est_mae"] < 0.04 and summ["drift_statistic"].startswith("label-shift")
    assert {"period", "period_start", "month", "pos_rate_est_label_free"} <= set(tab.columns)


def test_n16_adjusted_statistic_tracks_real_decay():
    df, pr, yr = _temporal(drift=lambda f: f)
    tab, summ = RW.n16_temporal(df, {"m": df.s.values}, pr, y_ref=yr, min_n=200)
    assert tab["auc_m"].iloc[0] - tab["auc_m"].iloc[-1] > 0.05
    assert summ["spearman_drift_vs_auc"] <= -0.4 and summ["spearman_p"] < 0.05


def test_n16_monthly_when_enough_months_and_not_run_without_dates():
    df, pr, yr = _temporal(n_days=240, per_day=40, pos_rate=lambda f: 0.5)
    _, summ = RW.n16_temporal(df, {"m": df.s.values}, pr, y_ref=yr, min_n=200)
    assert summ["bin"] == "month" and "auc_slope_per_month" in summ and summ["n_bins"] >= 6
    df["collection_timestamp"] = None
    assert RW.n16_temporal(df, {"m": df.s.values}, pr, y_ref=yr)[1]["status"] == "NOT_RUN"


def test_select_calibrator_does_not_let_saturated_errors_soften_the_bulk():
    """GPU run: NLL temperature T = 1.3-3.1 raised internal ECE in 4 of 5 seeds (e.g. 0.018 -> 0.082)."""
    rng = np.random.default_rng(3)

    def draw(n):
        q = rng.uniform(0.02, 0.98, n)
        y = (rng.random(n) < q).astype(int)
        p = q.copy()
        bad = rng.random(n) < 0.02
        p[bad], y[bad] = np.where(rng.random(bad.sum()) < 0.5, 1 - 1e-7, 1e-7), 0
        y[bad] = (p[bad] < 0.5).astype(int)
        return p, y
    pc, yc = draw(20000)
    pt, yt = draw(20000)
    ts = SEL.TemperatureScaler().fit(pc, yc)
    name, cal, tab = SEL.select_calibrator(pc, yc, seed=0)
    assert ts.T > 1.3 and SEL._ece(yt, ts.transform(pt)) > SEL._ece(yt, pt)
    assert name != "temperature" and set(tab.calibrator) == {"none", "temperature", "platt", "isotonic"}
    assert SEL._ece(yt, cal.transform(pt)) <= SEL._ece(yt, pt) + 0.01


def test_red_flag_audit_explains_small_positive_benchmarks_and_uses_posix_paths(tmp_path):
    d = tmp_path / "07_RESULTS" / "real_world"
    d.mkdir(parents=True)
    pd.DataFrame({"benchmark": ["benchmark-005", "benchmark-5"], "base_rate": [0.0005, 0.05], "file": [43, 1],
                  "n_phish": [45, 4751], "n_benign": [90248, 90248], "auc": [0.99938, 0.9991]}).to_csv(d / "n15_per_benchmark.csv", index=False)
    out = RW.red_flag_audit(tmp_path)
    k = out.set_index("row").kind
    assert k.loc[0].startswith("small-positive benchmark (n_pos = 45") and k.loc[1].startswith("MODEL CLAIM")
    assert set(out.file) == {"07_RESULTS/real_world/n15_per_benchmark.csv"}
    assert 0.003 < RW.auc_se(0.993, 45, 90248) < 0.02


def test_n16_figure_and_paper_text_accept_weekly_bins(tmp_path):
    from cipherqr import figures_v14 as F
    from cipherqr import paper_v14 as P
    R = tmp_path / "07_RESULTS" / "real_world"
    R.mkdir(parents=True)
    df, pr, yr = _temporal(pos_rate=lambda f: 0.5 + 0.45 * f)
    tab, summ = RW.n16_temporal(df, {"fusion_cal": df.s.values}, pr, y_ref=yr, min_n=200)
    tab.to_csv(R / "n16_monthly.csv", index=False)
    (R / "n16_summary.json").write_text(json.dumps(summ))
    (R / "corpus.json").write_text(json.dumps({"dev_source": "D02:train_projected", "n_dev": 10, "n_temporal_test": 5,
                                               "share_test_after_dev_max": 0.99}))
    (tmp_path / "08_FIGURES").mkdir()
    assert not str(F.fig_n16(tmp_path)).startswith("NOT_RUN")
    txt = P.section_text(tmp_path)
    m = P.macros(tmp_path)
    assert "label-shift-adjusted statistic" in txt and m["NsixteenUnit"] == "week" and m["NsixteenBins"] == str(summ["n_bins"])


def test_oc_verdict_new_and_v16_records(tmp_path):
    """The OC verdict is computed from the interval rule; a v1.6 record (5 shuffles, 0.549 +- 0.085) is inconclusive, not
    'failed by a point'."""
    R = tmp_path
    pd.DataFrame({"model": ["fusion_cal"], "val_auc": [0.9972], "internal_auc": [0.9964]}).to_csv(R / "model_results.csv", index=False)
    pd.DataFrame({"n_train": [1000, 323849], "gap": [0.021, 0.004]}).to_csv(R / "oc_learning_curve.csv", index=False)
    rng = np.random.default_rng(0)
    vals = list(0.5 + rng.normal(0, 0.1, 40))
    m, h = RW.perm_ci(vals)
    new = {"permutation_sanity": {"val_auc_permuted_labels": m, "ci99_lo": m - h, "ci99_hi": m + h, "n_perm": 40,
                                  "passes": RW.perm_passes(vals)}}
    (R / "overfitting_control.json").write_text(json.dumps(new))
    v = RW.summarise(R)["verdicts"]["OC"][0]
    assert v.startswith("SUPPORTED") and "40 shuffles" in v
    old = {"permutation_sanity": {"n": 50000, "n_perm": 5, "val_auc_permuted_labels": 0.5489594254225194,
                                  "val_auc_permuted_labels_sd": 0.08498101324431252}}
    (R / "overfitting_control.json").write_text(json.dumps(old))
    v = RW.summarise(R)["verdicts"]["OC"][0]
    assert v.startswith("NOT_SUPPORTED") and "too wide to conclude" in v and "from 5 shuffles" in v


def test_contribution_figure_reads_the_final_registry(tmp_path):
    """GPU run: F40 was drawn before the verdicts were written (27 of 38 shown as NOT_RUN)."""
    import inspect
    from cipherqr import figures as FG
    from cipherqr import pipeline as PL
    reg = tmp_path / "00_RESEARCH/novelty_registry"
    reg.mkdir(parents=True)
    pd.DataFrame({"contribution_id": ["C1", "N16", "N13"], "contribution_name": ["a", "b", "c"],
                  "classification": ["Novel — core"] * 3,
                  "validation_status": ["SUPPORTED [GPU]", "NOT_RUN (3 monthly bins)", "PARTIALLY_SUPPORTED (x)"]}).to_csv(
        reg / "novelty_registry.csv", index=False)
    assert FG.fig_contribution_summary(tmp_path) == "F40_contribution_summary"
    assert (tmp_path / "08_FIGURES/F40_contribution_summary.pdf").exists()
    src = inspect.getsource(PL.stage_finalize)
    assert src.index("novelty.update_from_results(st)") < src.index("figures.make_all(st)")
    assert "contribution_summary_fig(root)" in inspect.getsource(FG.make_all)


def test_calibrator_folds_follow_leakage_groups():
    """Cloud check of v1.7: with folds that split rows at random, isotonic was chosen and the internal ECE still rose (0.059 ->
    0.091): one large group where the model is confidently wrong sat in BOTH folds, so the calibrator learnt it. With folds of
    whole groups, a calibrator is judged on groups it has not seen, as on the test split."""
    rng = np.random.default_rng(5)

    def clean(n):
        q = rng.uniform(0.02, 0.98, n)
        return q, (rng.random(n) < q).astype(int)
    pc, yc = clean(6000)
    gc = np.array([f"g{i}" for i in rng.integers(0, 3000, 6000)], dtype=object)
    big = 900
    pc = np.r_[pc, np.full(big, 0.995)]
    yc = np.r_[yc, np.zeros(big, int)]
    gc = np.r_[gc, np.array(["shared-host"] * big, dtype=object)]
    pt, yt = clean(6000)
    f = SEL.group_folds(gc, seed=0)
    assert all(len(set(f[gc == g])) == 1 for g in ("shared-host", "g1", "g2"))
    n_s, cal_s, _ = SEL.select_calibrator(pc, yc, seed=0)
    n_g, cal_g, _ = SEL.select_calibrator(pc, yc, seed=0, groups=gc)
    assert n_s != "none" and n_g == "none"
    assert SEL._ece(yt, cal_g.transform(pt)) < SEL._ece(yt, cal_s.transform(pt))


def test_spearman_permutation_p_is_exact_on_few_points():
    """scipy's t-approximation gives p = 0 to a perfect order of 4 points; the exact p is 2/24."""
    r, p = RW.spearman_perm([1, 2, 3, 4], [4, 3, 2, 1])
    assert r == -1.0 and abs(p - 2 / 24) < 1e-12
    r, p = RW.spearman_perm(np.arange(5), np.arange(5))
    assert abs(p - 2 / 120) < 1e-12
    rng = np.random.default_rng(0)
    x = rng.normal(size=14)
    r, p = RW.spearman_perm(x, -x + rng.normal(0, 0.3, 14))
    assert r < -0.8 and p < 0.01
    assert np.isnan(RW.spearman_perm([1, 2], [2, 1])[1])
