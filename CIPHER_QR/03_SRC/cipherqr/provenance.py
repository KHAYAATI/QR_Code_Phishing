"""Provenance, streaming SHA-256, safe archive extraction, safe numpy unpickling, lineage.

A locally computed SHA-256 establishes integrity relative to a recorded snapshot;
it does not by itself establish authenticity. Publisher checksums (when the source
provides them) are verified separately and recorded as `publisher_verified`.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import datetime as dt
import hashlib
import json
import pickle
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

CHUNK = 1 << 20


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_hash(path: str | Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def str_sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


class UnsafeArchive(Exception):
    pass


def _check_member(dest: Path, name: str) -> Path:
    base = dest.resolve()
    from pathlib import PureWindowsPath
    w = PureWindowsPath(name)
    if Path(name).is_absolute() or w.is_absolute() or w.drive or w.root or ".." in w.parts:
        raise UnsafeArchive(f"path traversal rejected: {name}")
    target = (base / name).resolve()
    if target != base and base not in target.parents:
        raise UnsafeArchive(f"path traversal rejected: {name}")
    return target


_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_LIBARCHIVE_MAGIC = (b"Rar!\x1a\x07", b"7z\xbc\xaf\x27\x1c")


def _head(path, n: int = 8) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def _is_zip(path) -> bool:
    """v1.9 — a zip file STARTS with a zip record. zipfile.is_zipfile only looks for an end record in the last 64 KB, so it
    also accepts a RAR or tar archive whose last member is a zip; that inner zip would then be extracted alone (found with
    Data_sets.rar, which ends with QuishingDataset.zip)."""
    return _head(path, 4) in _ZIP_MAGIC and zipfile.is_zipfile(path)


def safe_extract(archive: str | Path, dest: str | Path, max_total_bytes: int = 200 * 2**30) -> list[str]:
    """Extract zip/tar rejecting absolute paths, '..' traversal, symlinks and zip bombs."""
    archive, dest = Path(archive), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out, total = [], 0
    if _is_zip(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                _check_member(dest, info.filename)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise UnsafeArchive(f"symlink rejected: {info.filename}")
                total += info.file_size
                if total > max_total_bytes:
                    raise UnsafeArchive("archive exceeds size budget")
            z.extractall(dest)
            out = [i.filename for i in z.infolist() if not i.is_dir()]
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members = t.getmembers()
            for m in members:
                _check_member(dest, m.name)
                if m.issym() or m.islnk() or m.isdev():
                    raise UnsafeArchive(f"link/device rejected: {m.name}")
                total += m.size
            if total > max_total_bytes:
                raise UnsafeArchive("archive exceeds size budget")
            t.extractall(dest, members=members, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest, members=members)
            out = [m.name for m in members if m.isfile()]
    else:
        raise UnsafeArchive(f"unsupported archive: {archive}")
    return out


_AE_IFREG, _AE_IFDIR = 0o100000, 0o040000


def _libarchive():
    """libarchive through ctypes (no Python package needed). It reads RAR 4/5, 7z, ISO and more, and ships with most Linux
    systems; Google Colab installs it in cell 0.0 when it is missing (libarchive13). On Windows, extract such an archive with
    7-Zip into DATA_INBOX instead: the notebook then finds the files in the folder."""
    c = ctypes
    for name in [n for n in (ctypes.util.find_library("archive"), "libarchive.so.13", "libarchive.so", "libarchive.13.dylib",
                             "libarchive.dylib", "archive.dll", "libarchive.dll") if n]:
        try:
            lib = c.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise UnsafeArchive("libarchive is not installed, so RAR/7z archives cannot be read here (Linux / Colab: "
                            "apt-get install libarchive13; Windows: extract the archive with 7-Zip into DATA_INBOX)")
    lib.archive_read_new.restype = c.c_void_p
    for f in ("archive_read_support_format_all", "archive_read_support_filter_all", "archive_read_free", "archive_read_data_skip",
              "archive_read_support_format_rar", "archive_read_support_format_rar5", "archive_read_support_format_7zip"):
        if hasattr(lib, f):
            getattr(lib, f).argtypes = [c.c_void_p]
    lib.archive_read_open_filename.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
    lib.archive_read_next_header.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    lib.archive_read_data.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
    lib.archive_read_data.restype = c.c_ssize_t
    lib.archive_error_string.argtypes = [c.c_void_p]
    lib.archive_error_string.restype = c.c_char_p
    for f, rt in (("archive_entry_pathname", c.c_char_p), ("archive_entry_pathname_utf8", c.c_char_p),
                  ("archive_entry_size", c.c_int64), ("archive_entry_filetype", c.c_uint),
                  ("archive_entry_hardlink", c.c_char_p), ("archive_entry_symlink", c.c_char_p)):
        if hasattr(lib, f):
            getattr(lib, f).argtypes = [c.c_void_p]
            getattr(lib, f).restype = rt
    return lib


def _la_formats(archive):
    """A file that starts like a RAR (or 7z) archive is read with that reader only: with every reader on, libarchive could
    also accept a zip found at its end, as zipfile.is_zipfile does."""
    head = _head(archive)
    return ("rar", "rar5") if head.startswith(b"Rar!\x1a\x07") else ("7zip",) if head.startswith(b"7z\xbc\xaf\x27\x1c") else None


def _la_walk(lib, archive, on_entry):
    a = lib.archive_read_new()
    try:
        fm = _la_formats(archive)
        if fm and all(hasattr(lib, f"archive_read_support_format_{f}") for f in fm):
            for f in fm:
                getattr(lib, f"archive_read_support_format_{f}")(a)
        else:
            lib.archive_read_support_format_all(a)
        lib.archive_read_support_filter_all(a)
        if lib.archive_read_open_filename(a, str(archive).encode(), 1 << 20) != 0:
            raise UnsafeArchive(f"cannot open {Path(archive).name}: {(lib.archive_error_string(a) or b'').decode(errors='replace')}")
        e = ctypes.c_void_p()
        while True:
            rc = lib.archive_read_next_header(a, ctypes.byref(e))
            if rc == 1:
                break
            if rc == -10:
                continue
            if rc < -20:
                raise UnsafeArchive(f"{Path(archive).name}: {(lib.archive_error_string(a) or b'').decode(errors='replace')}")
            raw = (lib.archive_entry_pathname_utf8(e) if hasattr(lib, "archive_entry_pathname_utf8") else None) or \
                lib.archive_entry_pathname(e)
            if not raw:
                raise UnsafeArchive(f"{Path(archive).name}: a member has no readable name")
            on_entry(a, e, raw.decode("utf-8", "replace"))
    finally:
        lib.archive_read_free(a)


def libarchive_extract(archive: str | Path, dest: str | Path, max_total_bytes: int = 200 * 2**30) -> list[str]:
    """Same rules as safe_extract: every member is checked BEFORE anything is written (no absolute path, no '..', no link
    or device, a size budget); the checks are repeated while writing."""
    lib, dest = _libarchive(), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    total = [0]

    def check(a, e, name):
        ft = lib.archive_entry_filetype(e)
        if lib.archive_entry_hardlink(e) or lib.archive_entry_symlink(e) or ft not in (_AE_IFREG, _AE_IFDIR):
            raise UnsafeArchive(f"link/device rejected: {name}")
        target = _check_member(dest, name)
        return ft, target

    def pre(a, e, name):
        check(a, e, name)
        total[0] += max(0, lib.archive_entry_size(e))
        if total[0] > max_total_bytes:
            raise UnsafeArchive("archive exceeds size budget")
        lib.archive_read_data_skip(a)
    _la_walk(lib, archive, pre)
    buf, out, written = ctypes.create_string_buffer(1 << 20), [], [0]

    def write(a, e, name):
        ft, t = check(a, e, name)
        if ft == _AE_IFDIR:
            t.mkdir(parents=True, exist_ok=True)
            lib.archive_read_data_skip(a)
            return
        t.parent.mkdir(parents=True, exist_ok=True)
        with open(t, "wb") as f:
            while True:
                k = lib.archive_read_data(a, buf, len(buf))
                if k < 0:
                    raise UnsafeArchive(f"{name}: {(lib.archive_error_string(a) or b'').decode(errors='replace')}")
                if k == 0:
                    break
                written[0] += k
                if written[0] > max_total_bytes:
                    raise UnsafeArchive("archive exceeds size budget")
                f.write(buf.raw[:k])
        out.append(name)
    _la_walk(lib, archive, write)
    return out


def extract_any(archive: str | Path, dest: str | Path, max_total_bytes: int = 200 * 2**30) -> list[str]:
    """v1.9 — the format is read from the FIRST bytes: zip and tar with the standard library (safe_extract); RAR, 7z and the
    rest with libarchive, under the same rules."""
    archive = Path(archive)
    if not _head(archive).startswith(_LIBARCHIVE_MAGIC) and (_is_zip(archive) or tarfile.is_tarfile(archive)):
        return safe_extract(archive, dest, max_total_bytes)
    return libarchive_extract(archive, dest, max_total_bytes)


_NUMPY_ALLOW = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _NUMPY_ALLOW:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name} (untrusted pickle)")


def safe_load_numpy_pickle(path: str | Path):
    """Load a pickle that may only contain numpy arrays (no arbitrary code execution)."""
    with open(path, "rb") as f:
        return _NumpyOnlyUnpickler(f).load()


FILE_FIELDS = ["dataset_id", "dataset_name", "dataset_version", "official_source_url", "download_url",
               "repository_revision", "git_commit", "zenodo_record_id", "doi", "license", "citation",
               "acquisition_timestamp_utc", "original_filename", "local_relative_path", "file_size_bytes",
               "sha256", "upstream_checksum", "upstream_checksum_algo", "checksum_verification_status",
               "download_status", "extraction_status", "schema_version"]


class ProvenanceStore:
    """Append-only provenance log + manifests in the data lake."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.lake = self.root / "01_DATA_LAKE"
        self.prov = self.lake / "10_PROVENANCE" / "provenance.jsonl"
        self.prov.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **kw):
        rec = {"ts": utcnow(), "event": event, **kw}
        with open(self.prov, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def record_file(self, path: Path, ds: dict, upstream: str | None = None, upstream_algo: str | None = None,
                    download_url: str = "", git_commit: str = "", download_status: str = "COMPLETED",
                    extraction_status: str = "NOT_APPLICABLE") -> dict:
        path = Path(path)
        sha = file_hash(path)
        status = "LOCAL_ONLY"
        if upstream:
            calc = file_hash(path, upstream_algo or "sha256")
            status = "PUBLISHER_VERIFIED" if calc.lower() == upstream.lower() else "MISMATCH"
        rec = {
            "dataset_id": ds["dataset_id"], "dataset_name": ds["name"], "dataset_version": ds.get("version", ""),
            "official_source_url": ds.get("official_url", ""), "download_url": download_url,
            "repository_revision": ds.get("revision", ""), "git_commit": git_commit,
            "zenodo_record_id": ds.get("zenodo_record", ""), "doi": ds.get("doi", ""),
            "license": ds.get("license", ""), "citation": ds.get("citation", ""),
            "acquisition_timestamp_utc": utcnow(), "original_filename": path.name,
            "local_relative_path": str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path),
            "file_size_bytes": path.stat().st_size, "sha256": sha, "upstream_checksum": upstream or "",
            "upstream_checksum_algo": upstream_algo or "", "checksum_verification_status": status,
            "download_status": download_status, "extraction_status": extraction_status, "schema_version": "1.0",
        }
        self.log("file_recorded", **rec)
        if status == "MISMATCH":
            raise ValueError(f"checksum mismatch for {path}")
        return rec

    def write_download_manifest(self, records: list[dict]):
        df = pd.DataFrame(records, columns=FILE_FIELDS)
        out = self.lake / "09_MANIFESTS" / "download_manifest.parquet"
        if out.exists():
            df = pd.concat([pd.read_parquet(out), df]).drop_duplicates(["local_relative_path", "sha256"], keep="last")
        df.to_parquet(out, index=False)
        lines = [f"{r.sha256}  {r.local_relative_path}" for r in df.itertuples()]
        (self.lake / "11_CHECKSUMS" / "SHA256SUMS.txt").write_text("\n".join(sorted(set(lines))) + "\n", encoding="utf-8")
        df.to_csv(self.lake / "00_REGISTRY" / "data_sources.csv", index=False)
        return df

    def verify_all(self) -> pd.DataFrame:
        """Re-hash every file in SHA256SUMS.txt; detects silent corruption of the raw zone."""
        sums = self.lake / "11_CHECKSUMS" / "SHA256SUMS.txt"
        rows = []
        if sums.exists():
            for line in sums.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                sha, rel = line.split("  ", 1)
                p = self.root / rel
                ok = p.exists() and file_hash(p) == sha
                rows.append({"path": rel, "expected": sha, "ok": ok})
        return pd.DataFrame(rows)


def write_lineage(df: pd.DataFrame, root: Path, name: str = "lineage.parquet"):
    cols = [c for c in ["sample_id", "parent_sample_id", "source_dataset", "source_file_sha256",
                        "transformation_id", "generator_id", "preprocessing_version", "lineage_id",
                        "assigned_split"] if c in df.columns]
    out = Path(root) / "01_DATA_LAKE" / "10_PROVENANCE" / name
    df[cols].to_parquet(out, index=False)
    return out
