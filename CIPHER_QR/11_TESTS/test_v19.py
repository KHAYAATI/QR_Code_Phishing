"""v1.9 regression tests — every dataset of an archive put in DATA_INBOX: RAR/7z/zip/tar unpacking with member checks
(libarchive), nested archives, the inventory, image-folder datasets D15/D16 (class from the nearest folder, D16 payloads
unwrapped, measured QR versions), the D05 open-tier complement, day-first dates and the E36 shortcut audit."""
import io
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_SRC"))

from cipherqr import acquisition as AQ
from cipherqr import harmonize as H
from cipherqr import provenance as PV
from cipherqr import registry as RG


def _libarchive_or_skip():
    try:
        PV._libarchive()
    except PV.UnsafeArchive as e:
        pytest.skip(str(e))


def _tar(path, members):
    """members: {name: bytes}, written with tarfile and read back through libarchive."""
    with tarfile.open(path, "w:gz") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))


def test_libarchive_extracts_like_the_standard_library(tmp_path):
    _libarchive_or_skip()
    mem = {"Data sets/a.csv": b"url,label\nhttps://x.invalid/,1\n", "Data sets/sub/b.json": b"[]", "c.bin": bytes(range(256)) * 9000}
    _tar(tmp_path / "bundle.tar.gz", mem)
    out = PV.libarchive_extract(tmp_path / "bundle.tar.gz", tmp_path / "la")
    assert sorted(out) == sorted(mem)
    for name, data in mem.items():
        assert (tmp_path / "la" / name).read_bytes() == data


@pytest.mark.parametrize("bad", ["../evil.txt", "ok/../../evil.txt", "ABSOLUTE"])
def test_libarchive_refuses_traversal_before_writing_anything(tmp_path, bad):
    _libarchive_or_skip()
    bad = str(tmp_path / "evil_abs.txt") if bad == "ABSOLUTE" else bad
    _tar(tmp_path / "bad.tar.gz", {"first_ok.txt": b"1", bad: b"2"})
    with pytest.raises(PV.UnsafeArchive):
        PV.libarchive_extract(tmp_path / "bad.tar.gz", tmp_path / "out" / "x")
    assert not list((tmp_path / "out").rglob("*.txt"))
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "evil_abs.txt").exists()


def test_libarchive_refuses_links(tmp_path):
    _libarchive_or_skip()
    with tarfile.open(tmp_path / "link.tar.gz", "w:gz") as t:
        ti = tarfile.TarInfo("ok.txt")
        ti.size = 1
        t.addfile(ti, io.BytesIO(b"1"))
        ln = tarfile.TarInfo("escape")
        ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
        t.addfile(ln)
    with pytest.raises(PV.UnsafeArchive):
        PV.libarchive_extract(tmp_path / "link.tar.gz", tmp_path / "out")
    assert not list((tmp_path / "out").rglob("*"))


def test_extract_any_reads_zip_without_libarchive(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("x/y.txt", "hello")

    def no_libarchive():
        raise AssertionError("a zip file must not need libarchive")
    monkeypatch.setattr(PV, "_libarchive", no_libarchive)
    assert PV.extract_any(tmp_path / "a.zip", tmp_path / "o") == ["x/y.txt"]
    assert (tmp_path / "o" / "x" / "y.txt").read_text() == "hello"


def test_a_rar_that_ends_with_a_zip_is_not_read_as_that_zip(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("inner.txt", "only the last member")
    blob = tmp_path / "bundle.rar"
    blob.write_bytes(b"Rar!\x1a\x07\x01\x00" + b"\x00" * 300 + inner.getvalue())
    assert zipfile.is_zipfile(blob)
    assert not PV._is_zip(blob)
    with pytest.raises(PV.UnsafeArchive):
        PV.extract_any(blob, tmp_path / "out")
    assert not (tmp_path / "out" / "inner.txt").exists()
    tarred = tmp_path / "bundle.tar"
    with tarfile.open(tarred, "w") as t:
        ti = tarfile.TarInfo("data/q.zip")
        ti.size = len(inner.getvalue())
        t.addfile(ti, io.BytesIO(inner.getvalue()))
    assert PV.safe_extract(tarred, tmp_path / "t") == ["data/q.zip"]


def test_an_unreadable_archive_is_reported_not_fatal(tmp_path):
    inbox = tmp_path / "DATA_INBOX"
    inbox.mkdir()
    (inbox / "broken.rar").write_bytes(b"Rar!\x1a\x07\x01\x00" + b"\x00" * 64)
    log = AQ.unpack_inbox([inbox], tmp_path / "U")
    assert len(log) == 1 and log[0]["status"].startswith("NOT UNPACKED")


def test_a_dataset_bundle_next_to_the_notebook_is_used(tmp_path):
    (tmp_path / "Data_sets.rar").write_bytes(b"Rar!\x1a\x07\x01\x00")
    (tmp_path / "CIPHER_QR_repository.zip").write_bytes(b"PK")
    (tmp_path / "QuishingDataset.zip").write_bytes(b"PK")
    assert [p.name for p in AQ.stray_archives([tmp_path])] == ["Data_sets.rar"]


def _png_qr(path, payload, version=None, module_px=10):
    import cv2
    from cipherqr.qrrender import RenderConfig, make_qr
    _, img = make_qr(payload, RenderConfig(module_px=module_px, border=4, version=version))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


GOOD = [f"https://good{i}.example.org/" for i in range(6)]
BAD = [f"http://bad{i}-login.example.net/verify/account" for i in range(6)]


@pytest.fixture
def inbox(tmp_path):
    """DATA_INBOX holding one zip shaped like the user's Data_sets.rar: dataset files, a nested archive with the D15 folders,
    the D16 folders, and files that are not data."""
    pytest.importorskip("cv2")
    pytest.importorskip("segno")
    src = tmp_path / "bundle_src" / "Data sets"
    src.mkdir(parents=True)
    (src / "Excel_All_Features (1).csv").write_text("a,b,label\n1,2,benign\n")
    (src / "Excel_Top10_Features.csv").write_text("a,label\n1,benign\n")
    (src / "allbrands.txt").write_text("brand\n")
    (src / "autres data sets.txt").write_text("load_dataset(...)\n")
    for name, member in (("QuishingDataset.zip", "qr_codes_29.pickle"), ("PhishVN_v3.0.0_results_bundle.zip", "models/m.joblib"),
                         ("PhishVN_v3.1.1_open.zip", "data/dataset_url.csv")):
        with zipfile.ZipFile(src / name, "w") as z:
            z.writestr(member, "url,label\nhttp://a.example.top,phishing\n")
    d15 = tmp_path / "d15_src" / "1000 QR Images of Malicious and Benign QR codes 2025"
    for i in range(6):
        _png_qr(d15 / "benign_qr_images_500" / f"b{i}.png", GOOD[i])
        _png_qr(d15 / "malicious_qr_images_500" / f"m{i}.png", BAD[i])
    inner = src / "Dataset of 1000 Images" / "1000 QR Images of Malicious and Benign QR codes.zip"
    inner.parent.mkdir(parents=True)
    with zipfile.ZipFile(inner, "w") as z:
        for p in sorted(d15.rglob("*.png")):
            z.write(p, p.relative_to(d15.parent).as_posix())
    d16 = src / "Multi-version QR codes dataset"
    for v in (6, 10):
        for i in range(3):
            _png_qr(d16 / f"version_{v}" / "benign" / f"{i}.png", f"{100000 + i}    https://ok{i}.example.org/\nName: url, dtype: object", v)
            _png_qr(d16 / f"version_{v}" / "malicious" / f"{i}.png", f"{416254 + i}    http://phish{i}.example.net/adobe/\nName: url, dtype: object", v)
    box = tmp_path / "DATA_INBOX"
    box.mkdir()
    with zipfile.ZipFile(box / "Data_sets.zip", "w") as z:
        for p in sorted((tmp_path / "bundle_src").rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp_path / "bundle_src").as_posix())
    return box


def _unpack(inbox, tmp_path):
    log = AQ.unpack_inbox([inbox], tmp_path / "UNPACKED")
    deep = [inbox] + [Path(u["folder"]) for u in log if u["folder"]]
    return log, deep


def test_inbox_bundle_is_unpacked_found_and_inventoried(inbox, tmp_path):
    log, deep = _unpack(inbox, tmp_path)
    assert [u["status"].split(" ")[0] for u in log] == ["unpacked", "unpacked"]
    assert not any(("results_bundle" in u["archive"]) or ("Quishing" in u["archive"]) or ("open" in u["archive"]) for u in log)
    found = AQ.discover_local_files([inbox], deep_dirs=deep)
    folders = AQ.find_dataset_folders(deep, exclude=tmp_path / "lake")
    assert {k: sorted(p.name for p in v) for k, v in found.items()} == {
        "D01": ["Excel_All_Features (1).csv"], "D03": ["QuishingDataset.zip"], "D05": ["PhishVN_v3.1.1_open.zip"]}
    assert folders["D15"][0].name == "1000 QR Images of Malicious and Benign QR codes 2025"
    assert folders["D16"][0].name == "Multi-version QR codes dataset"
    inv = AQ.inventory(deep, {**found, **folders}, log)
    status = dict(zip(inv.item, inv.status))
    assert status["PhishVN_v3.0.0_results_bundle.zip"].startswith("not used: trained models")
    assert status["Excel_Top10_Features.csv"].startswith("not used: CIC-Trap4Phish")
    assert status["allbrands.txt"].startswith("not used") and status["autres data sets.txt"].startswith("not used")
    assert inv.set_index("dataset").loc["D15", "files"] == 12 and inv.set_index("dataset").loc["D16", "files"] == 12
    assert status["PhishVN_v3.1.1_open.zip"] == "used together with the download"
    assert status["Excel_All_Features (1).csv"].startswith("the source of this dataset")
    again = AQ.unpack_inbox([inbox], tmp_path / "UNPACKED")
    assert {u["status"] for u in again} == {"unpacked in an earlier session"}


def test_copy_into_the_lake_drops_upload_and_copy_suffixes(tmp_path):
    f = tmp_path / "40353503-Excel_All_Features (1).csv"
    f.write_text("x")
    out = AQ._copy_local(tmp_path / "run", RG.get("D01"), [f])
    assert [p.name for p in out] == ["Excel_All_Features.csv"]


def _lake(tmp_path, did, folder):
    root = tmp_path / "run"
    shutil.copytree(folder, root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / RG.get(did)["lake_dir"] / folder.name)
    return root


def test_d15_labels_come_from_the_class_folder_not_from_the_path(inbox, tmp_path):
    pytest.importorskip("zxingcpp")
    import segno
    from cipherqr.decoders import ZXingAdapter
    log, deep = _unpack(inbox, tmp_path)
    root = _lake(tmp_path, "D15", AQ.find_dataset_folders(deep)["D15"][0])
    df, X, extra = H.load_qr_image_folder(root, "D15", [ZXingAdapter()])
    assert len(df) == 12 and X.shape == (12, 1, 64, 64) and X.dtype == np.uint8 and len(extra) == 12
    lab = dict(zip(df.payload, df.harmonized_label))
    assert [lab[u] for u in GOOD] == [0] * 6 and [lab[u] for u in BAD] == [1] * 6
    assert set(df.original_label) == {"benign_qr_images_500", "malicious_qr_images_500"}
    want = {u: segno.make_qr(u, error="l", boost_error=False).version for u in GOOD + BAD}
    assert all(int(v) == want[u] for u, v in zip(df.payload, df.qr_version))
    assert set(df.qr_ecc) == {"L"} and (extra.image_side_px > 0).all()


def test_d16_payloads_are_unwrapped_and_the_measured_version_is_kept(inbox, tmp_path):
    pytest.importorskip("zxingcpp")
    from cipherqr.decoders import ZXingAdapter
    log, deep = _unpack(inbox, tmp_path)
    root = _lake(tmp_path, "D16", AQ.find_dataset_folders(deep)["D16"][0])
    df, X, extra = H.load_qr_image_folder(root, "D16", [ZXingAdapter()])
    assert len(df) == 12 and set(extra.payload_note) == {"pandas_repr_unwrapped"}
    assert df.payload.str.startswith("http").all() and not df.payload.str.contains("dtype").any()
    assert df.groupby("harmonized_label").size().to_dict() == {0: 6, 1: 6}
    assert sorted(df.qr_version.astype(int).unique()) == [6, 10] and sorted(extra.nominal_version.unique()) == [6, 10]
    assert set(df.template_id) == {"nominal_version_6", "nominal_version_10"}


def test_unwrap_pandas_repr():
    assert H.unwrap_pandas_repr("100000    https://www.akpsi.org/donations/\nName: url, dtype: object") == (
        "https://www.akpsi.org/donations/", False)
    assert H.unwrap_pandas_repr("7    http://a.example/very/long/pa...\nName: url, dtype: object") == ("http://a.example/very/long/pa...", True)
    assert H.unwrap_pandas_repr("https://plain.example/") == (None, False)


@pytest.mark.parametrize("version,px", [(1, 10), (2, 10), (7, 6), (15, 4), (25, 3), (40, 3)])
def test_estimate_qr_version_on_clean_renders(version, px):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("segno")
    from cipherqr.qrrender import RenderConfig, make_qr
    _, img = make_qr("https://a.io", RenderConfig(module_px=px, border=4, version=version))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert H.estimate_qr_version(g) == version
    assert H.estimate_qr_version(g, decoded_version=str(version)) == version
    assert H.estimate_qr_version(np.full((50, 50), 255, np.uint8)) is None


def test_phishvn_open_tier_table_with_day_first_dates(tmp_path):
    csv = tmp_path / "dataset_url.csv"
    pd.DataFrame({"channel": "url", "label": ["phishing", "benign", "phishing"], "collected_at": ["18/02/2025", "02/01/2025", "24/12/2024"],
                  "tier": ["gold", "silver", "bronze"], "split": ["train", "val", "test"],
                  "url": ["http://a.example.top", "https://b.example.vn/", "http://c.example.cc"], "url_norm": "x",
                  "id": ["1", "2", "3"]}).to_csv(csv, index=False)
    df = H.load_url_table(csv, "D05")
    assert list(df.harmonized_label) == [1, 0, 1] and list(df.payload) == ["http://a.example.top", "https://b.example.vn/", "http://c.example.cc"]
    assert list(pd.to_datetime(df.collection_timestamp, utc=True).dt.strftime("%Y-%m-%d")) == ["2025-02-18", "2025-01-02", "2024-12-24"]
    assert list(df.label_confidence) == ["gold", "silver", "bronze"] and list(df.assigned_split) == ["train", "val", "test"]


def test_dates_mixed_day_first_and_iso_in_one_column():
    out = H._parse_dates(pd.Series(["18/02/2025", "2024-12-01", None, "02/01/2025"]))
    assert [x.strftime("%Y-%m-%d") if pd.notna(x) else None for x in out] == ["2025-02-18", "2024-12-01", None, "2025-01-02"]


def test_dates_month_first_and_iso_are_unchanged():
    us = H._parse_dates(pd.Series(["02/18/2025", "12/24/2024"]))
    assert list(us.dt.strftime("%Y-%m-%d")) == ["2025-02-18", "2024-12-24"]
    iso = pd.Series(["2024-01-05T10:00:00Z", None, "2024-02-01"])
    assert H._parse_dates(iso).equals(pd.to_datetime(iso, errors="coerce", utc=True))


def test_contract_timestamp_rate_ignores_missing_dates():
    from cipherqr.datacontracts import check_frame
    df = pd.DataFrame({"sample_id": ["a", "b", "c"], "source_dataset": "D05", "payload": ["http://a.example", "http://b.example", "http://c.example"],
                       "harmonized_label": [0, 1, 1], "collection_timestamp": ["2025-02-18 00:00:00+00:00", np.nan, "NaT"]})
    rows = {r["check"]: r for r in check_frame(df, "t", min_minority_share=0.0)}
    assert rows["timestamp_parse_rate"]["status"] == "PASS"


def test_d05_open_tier_complements_the_zenodo_download(tmp_path, monkeypatch):
    root = tmp_path / "run"
    store = PV.ProvenanceStore(root)
    z = tmp_path / "inbox" / "PhishVN_v3.1.1_open.zip"
    z.parent.mkdir()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("data/dataset_url.csv", "url,label\nhttp://a.example.top,phishing\n")

    def fake_zenodo(root_, ds, store_):
        p = Path(root_) / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / "annotations.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("id,final_verdict\n1,phishing\n")
        return [store_.record_file(p, ds)]
    monkeypatch.setitem(AQ.METHODS, "zenodo", fake_zenodo)
    status, recs = AQ._acquire_one(root, RG.get("D05"), store, True, {"D05": [z]}, {})
    assert status == "COMPLETED (+ your local copy)" and len(recs) == 2
    base = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / RG.get("D05")["lake_dir"]
    assert (base / "extracted" / "PhishVN_v3.1.1_open" / "data" / "dataset_url.csv").exists()
    assert not RG.get("D06").get("local_complements")


def test_registry_holds_d15_and_d16():
    for did in ("D15", "D16"):
        d = RG.get(did)
        assert d["status"] == "active" and d["acquire"]["method"] == "local" and d["label_from_folder"] == {"benign": 0, "malicious": 1}
    assert RG.get("D15")["redistribution"] == "allowed with attribution" and RG.get("D15")["doi"] == "10.17632/cmhh7744sp.1"
    assert RG.get("D16")["redistribution"].startswith("not allowed (licence unknown)")
    assert RG.get("D05")["local_complements"] is True


def _audit_frame(n=400):
    y = np.repeat([0, 1], n // 2)
    df = pd.DataFrame({"harmonized_label": y, "qr_version": np.where(y == 1, 3, 2), "qr_ecc": "L",
                       "payload": [f"https://u{i}.example.org/" for i in range(n)],
                       "canonical_url_sha256": [f"{i:064x}" for i in range(n)], "sample_id": [f"s{i}" for i in range(n)]})
    X = np.random.default_rng(0).integers(0, 256, (n, 1, 64, 64), dtype=np.uint8)
    return df, X, pd.DataFrame({"image_side_px": np.where(y == 1, 370, 330)})


def test_e36_shortcut_audit_finds_a_planted_rendering_shortcut():
    from cipherqr import public_qr as PQ
    df, X, extra = _audit_frame()
    rows, single = PQ.shortcut_audit(df, X, extra, n_iter=50)
    assert min(r["auc"] for r in rows) > 0.95 and min(r["lo"] for r in rows) > 0.9
    kinds = {r["property"]: r["kind"] for r in single}
    assert kinds["image_side_px"] == "rendering (H36a)" and kinds["payload_length"] == "content (not in H36a)"


def test_e36_shortcut_audit_stays_near_chance_without_a_shortcut():
    from cipherqr import public_qr as PQ
    df, X, extra = _audit_frame()
    rows, _ = PQ.shortcut_audit(df.assign(qr_version=2), X, extra.assign(image_side_px=330), n_iter=50)
    assert max(r["auc"] for r in rows) < 0.65
