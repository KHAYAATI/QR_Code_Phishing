"""Authorised, resumable dataset acquisition with provenance (Zenodo, Hugging Face, GitHub, HTTP).

Rules enforced here:
* only public, unauthenticated endpoints listed in the registry are contacted;
* every file is hashed (SHA-256, streaming) and checked against the publisher checksum when given;
* archives are extracted with traversal/symlink protection;
* failures are recorded as FAILED/BLOCKED — never silently skipped.
v1.6: every network source is retried with back-off and tried a second time at the end of the stage; when a source stays
unreachable, the files you already downloaded (found automatically in DATA_INBOX, next to the notebook or in Downloads) are
used instead; datasets that no experiment uses are WITHDRAWN (not downloaded); a Hugging Face token is never required.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .provenance import ProvenanceStore, extract_any, safe_extract
from .registry import DATASETS, get

UA = {"User-Agent": "CIPHER-QR research data acquisition (offline analysis; no payload resolution)"}


def _requests():
    import requests
    return requests


def http_download(url: str, dest: Path, expected_size: int | None = None, timeout: int = 60) -> Path:
    """Resumable streaming download (HTTP Range)."""
    req = _requests()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    pos = part.stat().st_size if part.exists() else 0
    headers = dict(UA)
    if pos:
        headers["Range"] = f"bytes={pos}-"
    with req.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
        if r.status_code == 416:
            os.replace(part, dest)
            return dest
        r.raise_for_status()
        resume_ok = bool(pos and r.status_code == 206)
        with (open(part, "ab") if resume_ok else open(part, "wb")) as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(part, dest)
    return dest


def acquire_zenodo(root: Path, ds: dict, store: ProvenanceStore) -> list[dict]:
    req = _requests()
    rec_id = ds["acquire"]["record"]
    meta = _retry(lambda: req.get(f"https://zenodo.org/api/records/{rec_id}", headers=UA, timeout=60).json())
    dest_dir = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / f"zenodo_{rec_id}"
    out = []
    for f in meta.get("files", []):
        key = f.get("key") or f.get("filename")
        link = f.get("links", {}).get("self") or f"https://zenodo.org/records/{rec_id}/files/{key}?download=1"
        algo, _, upstream = (f.get("checksum") or ":").partition(":")
        p = _retry(lambda: http_download(link, dest_dir / key, f.get("size")), tries=4, wait=10.0)
        ext = "NOT_APPLICABLE"
        if p.suffix in (".zip", ".tar", ".gz", ".tgz"):
            safe_extract(p, dest_dir / (p.stem + "_extracted"))
            ext = "COMPLETED"
        out.append(store.record_file(p, {**ds, "version": meta.get("metadata", {}).get("version", "")},
                                     upstream=upstream or None, upstream_algo=algo or None, download_url=link,
                                     extraction_status=ext))
    sums = dest_dir / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and (dest_dir / parts[1].lstrip("*")).exists():
                store.record_file(dest_dir / parts[1].lstrip("*"), ds, upstream=parts[0], upstream_algo="sha256")
    return out


def acquire_github_raw(root: Path, ds: dict, store: ProvenanceStore) -> list[dict]:
    """v1.5: individual files of a public GitHub repository at a PINNED commit (raw.githubusercontent.com), no git needed
    (works on Windows without git) and no clone of unrelated large files."""
    a = ds["acquire"]
    dest = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / f"commit_{a['commit'][:12]}"
    out = []
    for fn in a["files"]:
        url = f"https://raw.githubusercontent.com/{a['owner']}/{a['repo']}/{a['commit']}/{fn}"
        target = dest / fn
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            _retry(lambda: http_download(url, target))
        out.append(store.record_file(target, {**ds, "revision": a["commit"]}, download_url=url, git_commit=a["commit"]))
    return out


def acquire_git(root: Path, ds: dict, store: ProvenanceStore, commit: str | None = None) -> list[dict]:
    url = ds["acquire"]["url"]
    dest = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / "repo"
    if not (dest / ".git").exists() and not (dest / "ARCHIVE_DOWNLOAD").exists():
        import shutil as _sh
        if _sh.which("git"):
            env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
                   "GIT_ASKPASS": "", "SSH_ASKPASS": ""}
            _retry(lambda: subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True, env=env, timeout=600,
                                          stdin=subprocess.DEVNULL), tries=3, wait=10.0)
        else:
            zp = http_download(url.rstrip("/") + "/archive/HEAD.zip", dest.parent / "repo_HEAD.zip")
            tmp = dest.parent / "repo_unpacked"
            safe_extract(zp, tmp)
            inner = next(p for p in tmp.iterdir() if p.is_dir())
            inner.rename(dest)
            (dest / "ARCHIVE_DOWNLOAD").write_text(url, encoding="utf-8")
    if commit:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
        if (dest / ".git").exists() else "archive:HEAD (no git)"
    files = ds["acquire"].get("files") or [p.name for p in dest.iterdir() if p.is_file()]
    out = []
    for fn in files:
        p = dest / fn
        ext = "NOT_APPLICABLE"
        if p.suffix == ".zip":
            safe_extract(p, dest.parent / "extracted")
            ext = "COMPLETED"
        out.append(store.record_file(p, ds, download_url=url, git_commit=head, extraction_status=ext))
    return out


def select_benchmark_files(repo_files, root_dir="benchmark", per_rate=None):
    """v1.6: the official base-rate benchmark lists the run actually uses — benign.txt, phish.txt and the first `per_rate`
    files of every benchmark-XXX folder in numeric order (the order N15 reads them in). 300 small files instead of ~980, so
    anonymous downloads stay under the Hub's rate limit and no token is needed. per_rate=None keeps every file."""
    keep, by_dir = [], {}
    for f in repo_files:
        if not f.startswith(root_dir + "/") or not f.endswith(".txt"):
            continue
        parts = f.split("/")
        if len(parts) == 2:
            keep.append(f)
        elif len(parts) == 3:
            by_dir.setdefault(parts[1], []).append(f)
    for d, fs in sorted(by_dir.items()):
        fs = sorted(fs, key=lambda x: (0, int(Path(x).stem)) if Path(x).stem.isdigit() else (1, Path(x).stem))
        keep += fs[:per_rate] if per_rate else fs
    return keep


def acquire_huggingface(root: Path, ds: dict, store: ProvenanceStore, max_rows: int | None = None,
                        bench_per_rate: int | None = 60) -> list[dict]:
    """Column-projected read of the HF parquet shards (skips the HTML column => no 37 GB download)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    a = ds["acquire"]
    api = HfApi()
    info = api.dataset_info(a["repo_id"], revision=a.get("revision", "main"))
    sha = info.sha
    fs = HfFileSystem()
    dest_dir = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / f"rev_{sha[:12]}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = []
    shards = [f for f in api.list_repo_files(a["repo_id"], repo_type="dataset", revision=sha) if f.endswith(".parquet")]
    for split in ("train", "test"):
        target = dest_dir / f"{split}_projected.parquet"
        meta = target.with_suffix(".meta.json")
        old_cap = json.loads(meta.read_text(encoding="utf-8")).get("max_rows") if meta.exists() else None
        stale = target.exists() and old_cap is not None and (max_rows is None or max_rows > old_cap)
        if stale:
            target.unlink()
        if not target.exists():
            tables, n = [], 0
            for sh in sorted(s for s in shards if f"/{split}" in "/" + s or s.startswith(split)):
                def _read_shard(sh=sh):
                    got = []
                    with fs.open(f"datasets/{a['repo_id']}@{sha}/{sh}", "rb", block_size=8 << 20) as fh:
                        pf = pq.ParquetFile(fh)
                        cols = [c for c in a["columns"] if c in pf.schema_arrow.names]
                        m = n
                        for rg in range(pf.num_row_groups):
                            t = pf.read_row_group(rg, columns=cols)
                            got.append(t)
                            m += t.num_rows
                            if max_rows and m >= max_rows:
                                break
                    return got
                got = _retry(_read_shard, tries=6, wait=10.0)
                tables += got
                n += sum(t.num_rows for t in got)
                print(f"  [{a['repo_id']}] {split}: {sh} -> {n:,} rows", flush=True)
                if max_rows and n >= max_rows:
                    break
            if tables:
                pq.write_table(_concat_any(tables), target)
                meta.write_text(json.dumps({"max_rows": max_rows, "rows": int(n), "revision": sha}), encoding="utf-8")
        if target.exists():
            out.append(store.record_file(target, {**ds, "revision": sha}, download_url=f"hf://{a['repo_id']}@{sha}"))
    if a.get("benchmarks"):
        from huggingface_hub import snapshot_download
        bdir = dest_dir / "benchmark_snapshot"
        try:
            want = select_benchmark_files(api.list_repo_files(a["repo_id"], repo_type="dataset", revision=sha),
                                          a["benchmarks"].split("/")[0], bench_per_rate)
            print(f"  [{a['repo_id']}] benchmark lists: {len(want)} files (resumable; long back-off on rate limits)", flush=True)
            _retry(lambda: snapshot_download(a["repo_id"], repo_type="dataset", revision=sha, allow_patterns=want or [a["benchmarks"]],
                                             local_dir=str(bdir), max_workers=2), tries=8, wait=30.0, max_wait=300.0)
        except Exception as e:
            store.log("benchmark_download_failed", dataset_id=ds["dataset_id"], error=str(e)[:300])
            print(f"[{a['repo_id']}] benchmark lists not downloaded after 8 tries ({type(e).__name__}); N15 is reported NOT RUN. "
                  "Re-running section 05 later resumes the download.")
        for p in sorted((bdir / "benchmark").glob("*.txt")):
            out.append(store.record_file(p, {**ds, "revision": sha}, download_url=f"hf://{a['repo_id']}@{sha}/benchmark/{p.name}"))
    return out


def _concat_any(tables):
    """Shards written at different releases can disagree on types (e.g. `date` timestamp vs string): promote, else
    cast every column to string. Never silently drops a column."""
    import pyarrow as pa
    try:
        return pa.concat_tables(tables, promote_options="permissive")
    except Exception:
        names = sorted({c for t in tables for c in t.column_names})
        fixed = []
        for t in tables:
            cols = {c: (t[c].cast(pa.string()) if c in t.column_names else pa.nulls(t.num_rows, pa.string())) for c in names}
            fixed.append(pa.table(cols))
        return pa.concat_tables(fixed)


def _retry(fn, tries=4, wait=5.0, max_wait=300.0):
    """Network calls are retried with exponential back-off (HF / Zenodo rate limits, transient resets)."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            if k == tries - 1:
                raise
            w = min(wait * 2 ** k, max_wait)
            print(f"  [retry {k + 1}/{tries - 1}] {type(e).__name__}: {str(e)[:120]} — waiting {w:.0f} s", flush=True)
            time.sleep(w)


def acquire_http(root: Path, ds: dict, store: ProvenanceStore) -> list[dict]:
    url = ds["acquire"]["url"]
    dest = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"] / Path(url.split("?")[0]).name
    p = _retry(lambda: http_download(url, dest), tries=4, wait=10.0)
    ext = "NOT_APPLICABLE"
    if p.suffix == ".zip":
        safe_extract(p, p.parent / "extracted")
        ext = "COMPLETED"
    return [store.record_file(p, ds, download_url=url, extraction_status=ext)]


def register_local(root: Path, ds: dict, store: ProvenanceStore) -> list[dict]:
    """For manual/form-based sources: hash whatever the user placed in the raw folder."""
    d = root / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"]
    out = []
    files = [p for p in sorted(d.rglob("*")) if p.is_file() and ".git" not in p.parts and not p.name.endswith(".part")
             and "extracted" not in p.relative_to(d).parts]
    for p in files:
        ext = "NOT_APPLICABLE"
        if p.suffix.lower() == ".zip":
            try:
                safe_extract(p, d / "extracted" / p.stem)
                ext = "COMPLETED"
            except Exception as e:
                ext = f"FAILED: {type(e).__name__}"
        out.append(store.record_file(p, ds, download_status="USER_PROVIDED", extraction_status=ext))
    return out


METHODS = {"zenodo": acquire_zenodo, "git": acquire_git, "huggingface": acquire_huggingface, "http": acquire_http,
           "github_raw": acquire_github_raw}

LOCAL_PATTERNS = {
    "D01": [r"(^|.*[-_ ])(excel|word|pdf|html)_all_features.*\.csv$"],
    "D02": [r".*phreshphish.*\.(csv|parquet)$"],
    "D06": [r".*phiusiil.*\.(zip|csv)$"],
    "D14": [r"^data_(legitimate_36400|phishing_37175)\.json$"],
    "D03": [r"^([0-9a-f]{8}-)?quishingdataset( \(\d+\))?\.zip$"],
    "D05": [r"^([0-9a-f]{8}-)?phishvn.*open.*\.zip$"],
}

CONTAINER_SUFFIXES = (".rar", ".zip", ".7z", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")
UNPACK_BUDGET = 20 * 2**30
NOT_DATA = [
    (r".*results_bundle.*", "trained models and predictions of another study, not data (third-party pickles are never opened)"),
    (r"^(allbrands|keywords)\.txt$", "brand / keyword word list of the Ebbu2017 repository: an auxiliary lexicon, not labelled data"),
    (r"^autres data sets\.txt$", "a note listing Hugging Face datasets: D02, D12 and D13 are downloaded from the Hub"),
    (r"^excel_top10_features.*\.csv$", "CIC-Trap4Phish: the same 20,000 rows as Excel_All_Features.csv with 10 of its features; "
                                        "D01 is audited on all features"),
]


def _sig_d15(d: Path) -> bool:
    names = {p.name.lower() for p in d.iterdir() if p.is_dir()}
    return {"benign_qr_images_500", "malicious_qr_images_500"} <= names


def _sig_d16(d: Path) -> bool:
    vs = [p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"version_\d+", p.name.lower())]
    return len(vs) >= 2 and all((p / "benign").is_dir() and (p / "malicious").is_dir() for p in vs)


LOCAL_FOLDERS = {"D15": _sig_d15, "D16": _sig_d16}


def _dataset_of(name: str) -> str | None:
    n = name.lower()
    return next((did for did, pats in LOCAL_PATTERNS.items() if any(re.match(pt, n) for pt in pats)), None)


def _not_data(name: str) -> str | None:
    n = name.lower()
    return next((why for pat, why in NOT_DATA if re.match(pat, n)), None)


def _is_container(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith(CONTAINER_SUFFIXES) and _dataset_of(n) is None and _not_data(n) is None


def _walk_files(base: Path, max_depth: int = 4):
    """Files under `base`, `max_depth` folder levels deep at most; hidden files and folders are skipped."""
    stack = [(Path(base), 0)]
    while stack:
        d, k = stack.pop()
        try:
            items = sorted(d.iterdir())
        except OSError:
            continue
        for p in items:
            if p.name.startswith("."):
                continue
            if p.is_dir():
                if k < max_depth:
                    stack.append((p, k + 1))
            elif p.is_file():
                yield p


def stray_archives(dirs) -> list[Path]:
    """Archives named like a dataset bundle ('Data_sets.rar', 'datasets.zip') at the top level of folders that are not a
    DATA_INBOX (the notebook folder, e.g. /content on Colab, or Downloads): used as well, so an upload to the wrong folder
    still works."""
    out = []
    for d in dirs:
        d = Path(d)
        if d.is_dir():
            out += [f for f in sorted(d.iterdir()) if f.is_file() and _is_container(f) and re.search(r"data[ _-]?sets?", f.name, re.I)]
    return out


def unpack_inbox(dirs, dest, max_depth: int = 3, extra_files=()) -> list[dict]:
    """Unpacks every archive found in `dirs` (DATA_INBOX folders, searched 4 levels deep), plus `extra_files`, and the
    archives found inside them (up to `max_depth` levels of nesting) into `dest/<name>-<sha8>`, once: a folder that holds its
    '.unpacked' mark is reused in later sessions. An archive that cannot be read is reported, never fatal."""
    dest = Path(dest)
    todo = [(f, 0) for d in dirs if Path(d).is_dir() for f in _walk_files(Path(d)) if _is_container(f)]
    todo += [(Path(f), 0) for f in extra_files]
    log, seen = [], set()
    while todo:
        a, depth = todo.pop(0)
        try:
            h = _sha256(a)
        except OSError as e:
            log.append({"archive": a.name, "sha256": "", "folder": "", "files": 0, "status": f"NOT UNPACKED: {e}"})
            continue
        if h in seen:
            continue
        seen.add(h)
        out = dest / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', a.name)[:60]}-{h[:8]}"
        mark = out / ".unpacked"
        try:
            if mark.exists():
                status = "unpacked in an earlier session"
            else:
                t0 = time.time()
                extract_any(a, out, UNPACK_BUDGET)
                mark.write_text(h, encoding="utf-8")
                status = f"unpacked ({time.time() - t0:.0f} s)"
        except Exception as e:
            log.append({"archive": a.name, "sha256": h, "folder": "", "files": 0,
                        "status": f"NOT UNPACKED: {type(e).__name__}: {str(e)[:200]}"})
            continue
        files = [f for f in out.rglob("*") if f.is_file() and f.name != ".unpacked"]
        log.append({"archive": a.name, "sha256": h, "folder": str(out), "files": len(files), "status": status})
        if depth < max_depth:
            todo += [(f, depth + 1) for f in sorted(files) if _is_container(f)]
    return log


def find_dataset_folders(bases, exclude=None, max_depth: int = 4) -> dict:
    """{dataset_id: [folder]} for the image datasets published as folders (LOCAL_FOLDERS), searched under `bases` (DATA_INBOX
    and the unpacked archives only, never Downloads), skipping `exclude` (the run's own data lake)."""
    ex = Path(exclude).resolve() if exclude else None
    found = {}
    for b in bases:
        stack = [(Path(b), 0)] if Path(b).is_dir() else []
        while stack:
            d, k = stack.pop()
            r = d.resolve()
            if ex is not None and (r == ex or ex in r.parents):
                continue
            try:
                hit = next((did for did, sig in LOCAL_FOLDERS.items() if did not in found and sig(d)), None)
                subs = [p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")]
            except OSError:
                continue
            if hit:
                found[hit] = [d]
                continue
            if k < max_depth:
                stack += [(p, k + 1) for p in sorted(subs, reverse=True)]
    return found


def inventory(deep_dirs, found: dict, unpacked: list):
    """v1.9 — one row per archive, per dataset file or folder found and per file that is NOT used, with the reason."""
    import pandas as pd
    rows, used = [], {}
    for did, paths in sorted(found.items()):
        ds = get(did)
        m = ds["acquire"]["method"]
        how = ("the source of this dataset (no download exists without a sign-in or a form)" if m in ("local", "manual", "manual_or_direct")
               else "used together with the download" if ds.get("local_complements")
               else "offline copy: used if the download fails")
        known = set((ds.get("known_sha256") or {}).values())
        for p in paths:
            p = Path(p)
            n = sum(1 for x in p.rglob("*") if x.is_file()) if p.is_dir() else 1
            same = " (identical to the file of the reported GPU run)" if p.is_file() and known and _sha256(p) in known else ""
            rows.append({"item": p.name, "kind": "folder" if p.is_dir() else "file", "files": n, "dataset": did, "status": how + same})
            used[str(p.resolve())] = did
    rows += [{"item": u["archive"], "kind": "archive", "files": u.get("files", 0), "dataset": "", "status": u["status"]} for u in unpacked]
    roots = [Path(x) for x in used]
    seen = set()
    for base in deep_dirs:
        if not Path(base).is_dir():
            continue
        for f in _walk_files(Path(base), 6):
            r = f.resolve()
            if r in seen or str(r) in used or _is_container(f) or f.name == ".unpacked" or any(x in r.parents for x in roots):
                continue
            seen.add(r)
            why = _not_data(f.name)
            if why is None and _dataset_of(f.name):
                why = f"another copy of a {_dataset_of(f.name)} file (the same file is used once)"
            rows.append({"item": f.name, "kind": "file", "files": 1, "dataset": "",
                         "status": "not used: " + (why or "not recognised (name it like the dataset's original file, or pass it "
                                                          "with LOCAL_SOURCES in cell 0.1)")})
    return pd.DataFrame(rows, columns=["item", "kind", "files", "dataset", "status"])


def default_inbox_dirs(root: Path, search_downloads: bool = True) -> list[Path]:
    root = Path(root)
    dirs = [root.parent / "DATA_INBOX", root / "DATA_INBOX", root.parent]
    if search_downloads:
        dirs.append(Path.home() / "Downloads")
    return dirs


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def discover_local_files(dirs, patterns: dict | None = None, deep_dirs=()) -> dict:
    """{dataset_id: [Path, ...]} for the known dataset files in the top level of each folder (no recursion, so a Downloads
    folder is only listed, never crawled) and, v1.9, anywhere inside `deep_dirs` (DATA_INBOX and the archives unpacked from
    it). Identical files (same SHA-256, e.g. 'x.csv' and 'x (1).csv') are kept once; upload prefixes such as '40353503-'
    are allowed by the patterns."""
    patterns = patterns or LOCAL_PATTERNS
    found, seen = {}, set()
    listing = [(Path(d), False) for d in dirs] + [(Path(d), True) for d in deep_dirs]
    for d, deep in listing:
        if not d.is_dir():
            continue
        for f in (list(_walk_files(d, 6)) if deep else sorted(d.iterdir())):
            if not f.is_file():
                continue
            name = f.name.lower()
            for did, pats in patterns.items():
                if any(re.match(pt, name) for pt in pats):
                    try:
                        h = _sha256(f)
                    except OSError:
                        continue
                    if h not in seen:
                        seen.add(h)
                        found.setdefault(did, []).append(f)
                    break
    return found


def _clean_name(name: str) -> str:
    """Drops an upload prefix ('40353503-Excel...' -> 'Excel...') and a copy suffix ('x (1).csv' -> 'x.csv')."""
    return re.sub(r" \(\d+\)(?=\.[^.]+$)", "", re.sub(r"^[0-9a-f]{8}-", "", name))


def _copy_local(root: Path, ds: dict, files) -> list[Path]:
    """Copy (never move) the user's files or folders into the immutable raw zone."""
    d = Path(root) / "01_DATA_LAKE" / "01_RAW_IMMUTABLE" / ds["lake_dir"]
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files or []:
        f = Path(f)
        t = d / _clean_name(f.name)
        if f.is_dir():
            shutil.copytree(f, t, dirs_exist_ok=True)
        elif not t.exists():
            shutil.copy2(f, t)
        out.append(t)
    return out


def _use_local(root: Path, ds: dict, files, store: ProvenanceStore) -> list[dict]:
    """Copy the user's files into the immutable raw zone, then hash/extract them like any download."""
    _copy_local(root, ds, files)
    return register_local(root, ds, store)


def _add_local(root: Path, ds: dict, files, store: ProvenanceStore) -> list[dict]:
    """v1.9 — a local copy that COMPLEMENTS a download (D05: the Zenodo record archives the code release, whose only labelled
    URLs are annotation samples of a few dozen rows; the open tier holds the dataset):
    only the copied files are recorded, as provided by the user."""
    recs = []
    for t in _copy_local(root, ds, files):
        for p in ([t] if t.is_file() else sorted(x for x in t.rglob("*") if x.is_file())):
            ext = "NOT_APPLICABLE"
            if p.suffix.lower() == ".zip":
                try:
                    safe_extract(p, p.parent / "extracted" / p.stem)
                    ext = "COMPLETED"
                except Exception as e:
                    ext = f"FAILED: {type(e).__name__}"
            recs.append(store.record_file(p, ds, download_status="USER_PROVIDED", extraction_status=ext))
    return recs


def _acquire_one(root, ds, store, allow_network, local_files, kw):
    did, m = ds["dataset_id"], ds["acquire"]["method"]
    if m == "generated":
        return "NOT_APPLICABLE", []
    if m == "withdrawn":
        return f"WITHDRAWN: {ds['acquire'].get('reason', 'not used by any experiment')}", []
    if m in ("local", "manual", "manual_or_direct"):
        recs = _use_local(root, ds, local_files.get(did), store) if local_files.get(did) else register_local(root, ds, store)
        if recs:
            return f"COMPLETED_FROM_LOCAL ({len(recs)} file(s))", recs
        return "SKIPPED (optional: no file found; put it in DATA_INBOX next to the notebook)", []
    if not (m in METHODS and allow_network):
        recs = _use_local(root, ds, local_files.get(did), store) if local_files.get(did) else register_local(root, ds, store)
        return ("COMPLETED_FROM_LOCAL (network disabled)" if recs else "BLOCKED (network disabled and no local copy)"), recs
    try:
        kwargs = {}
        if m == "huggingface":
            kwargs = {"max_rows": kw.get("max_rows"), "bench_per_rate": kw.get("bench_per_rate", 60)}
        recs = METHODS[m](root, ds, store, **kwargs)
        if recs and ds.get("local_complements") and local_files.get(did):
            return "COMPLETED (+ your local copy)", recs + _add_local(root, ds, local_files.get(did), store)
        return ("COMPLETED" if recs else "FAILED: the source returned no file"), recs
    except Exception as e:
        store.log("acquisition_failed", dataset_id=did, error=str(e)[:500])
        recs = _use_local(root, ds, local_files.get(did), store) if local_files.get(did) else register_local(root, ds, store)
        why = f"{type(e).__name__}: {str(e)[:140]}"
        return (f"COMPLETED_FROM_LOCAL (network failed: {why})" if recs else f"FAILED: {why}"), recs


def acquire(root: Path, ids: list[str] | None = None, allow_network: bool = True, local_files: dict | None = None,
            second_pass_wait: float = 60.0, **kw) -> dict:
    root = Path(root)
    store = ProvenanceStore(root)
    local_files = local_files or {}
    status, records = {}, []
    todo = [ds for ds in DATASETS if not ids or ds["dataset_id"] in ids]
    for ds in todo:
        status[ds["dataset_id"]], recs = _acquire_one(root, ds, store, allow_network, local_files, kw)
        records += recs
    failed = [ds for ds in todo if str(status[ds["dataset_id"]]).startswith("FAILED")]
    if failed and allow_network:
        print(f"second acquisition pass in {second_pass_wait:.0f} s for: {[d['dataset_id'] for d in failed]}", flush=True)
        time.sleep(second_pass_wait)
        for ds in failed:
            status[ds["dataset_id"]], recs = _acquire_one(root, ds, store, allow_network, local_files, kw)
            records += recs
    if records:
        store.write_download_manifest(records)
    return status


def ds(ds_id):
    return get(ds_id)
