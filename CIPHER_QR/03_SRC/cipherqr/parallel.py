"""Light-weight parallel workers (no torch import) for rendering, decoding and verification.
Uses joblib/loky processes: works on Windows (spawn) because every worker is an importable module function and
stage_setup exports 03_SRC on PYTHONPATH for child processes."""
from __future__ import annotations

import os

import numpy as np
from dataclasses import replace


def n_jobs_default():
    """Workstations keep two cores free; v1.8: small machines (<= 4 cores, e.g. Colab's 2 vCPUs) use every core (the old rule
    left one worker on Colab)."""
    c = os.cpu_count() or 2
    return c if c <= 4 else c - 2


def pmap(fn, chunks, n_jobs=None):
    """Ordered parallel map over chunks; falls back to serial for n_jobs == 1 or a single chunk."""
    n_jobs = n_jobs or n_jobs_default()
    chunks = list(chunks)
    if n_jobs == 1 or len(chunks) <= 1:
        return [fn(*c) for c in chunks]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, backend="loky")(delayed(fn)(*c) for c in chunks)


def chunked(n, size):
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def render_chunk(payloads, salt="large", heldout=False, size=64, pad_version=None):
    """Label-independent rendering: Z ~ factorial design seeded by SHA256(payload‖salt) — never by the label.
    pad_version=V (N14): QR version = max(minimal version, V), so for payloads that fit in V the version no longer carries
    the payload length (a label proxy: phishing URLs are longer)."""
    from .cfbench import sample_configs
    from .qrrender import make_qr, to_model_input
    n = len(payloads)
    out = np.zeros((n, 1, size, size), np.uint8)
    ok = np.zeros(n, bool)
    meta = []
    for i, p in enumerate(payloads):
        try:
            cfg = sample_configs(p, 1, heldout=heldout, salt=salt)[0]
            if pad_version:
                try:
                    mat, img = make_qr(p, replace(cfg, version=int(pad_version)))
                    cfg = replace(cfg, version=int(pad_version))
                except Exception:
                    mat, img = make_qr(p, cfg)
            else:
                mat, img = make_qr(p, cfg)
            out[i, 0] = np.round(to_model_input(img, size) * 255).astype(np.uint8)
            ok[i] = True
            meta.append((cfg.id(), cfg.generator, cfg.error, (mat.shape[0] - 17) // 4))
        except Exception:
            meta.append(("ENCODE_FAIL", "", "", -1))
    return out, ok, meta


def render_matrices_chunk(mats, size=64):
    """Original module matrices (e.g. Trad & Chehab, real generator) -> model inputs."""
    from .qrrender import RenderConfig, render, to_model_input
    cfg = RenderConfig(generator="matrix", module_px=4, border=4)
    return np.stack([np.round(to_model_input(render(m, cfg), size) * 255).astype(np.uint8)[None] for m in mats])


def _atomic_write(path, write):
    """write(tmp_path) then rename: a file on disk is always complete (an interrupted session leaves no half file)."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def render_to_memmap(payloads, path, n_jobs=None, salt="large", heldout=False, chunk=1500, pad_version=None, part_size=None):
    """Streams parallel renders into a (N,1,64,64) uint8 .npy memmap. Re-uses an existing file built from the same inputs.
    v1.8 — resumable: the renders are made in PARTS that are saved as they finish (<file>.parts/<key>/part_XXXXX.npy + .json), so
    an interrupted run (e.g. a Colab disconnection) starts again at the first missing part; the memmap is then assembled from the
    parts. The output is bit-identical to a single pass: every image depends only on its payload, salt, heldout and pad_version.
    The parts are kept when the run is mirrored (CIPHERQR_KEEP_RENDER_PARTS=1: they are what the mirror stores), else deleted."""
    import hashlib
    import json
    import time
    from pathlib import Path
    path = Path(path)
    key = hashlib.sha256(("\n".join(payloads) + f"|{salt}|{heldout}|{pad_version}").encode("utf-8", "surrogatepass")).hexdigest()[:16]
    side = path.with_suffix(".json")
    n = len(payloads)
    if path.exists() and side.exists():
        try:
            info = json.loads(side.read_text(encoding="utf-8"))
        except ValueError:
            info = {}
        if info.get("key") == key and info.get("n", n) == n:
            return np.load(path, mmap_mode="r"), np.array(info["ok"], bool), info["meta"]
    n_jobs = n_jobs or n_jobs_default()
    pdir = path.with_name(path.name + ".parts") / key
    pdir.mkdir(parents=True, exist_ok=True)
    psize = int(part_size or os.environ.get("CIPHERQR_RENDER_PART_SIZE") or chunk * max(1, n_jobs) * 4)
    psize = max(chunk, psize // chunk * chunk)
    parts = chunked(n, psize)
    t0, done_before, last = time.perf_counter(), 0, 0.0
    for j, (a, b) in enumerate(parts):
        px, pj = pdir / f"part_{j:05d}.npy", pdir / f"part_{j:05d}.json"
        if px.exists() and pj.exists():
            try:
                if np.load(px, mmap_mode="r").shape == (b - a, 1, 64, 64):
                    done_before += 1
                    continue
            except ValueError:
                pass
        spans = [(a + u, a + v) for u, v in chunked(b - a, chunk)]
        res = pmap(render_chunk, [(payloads[u:v], salt, heldout, 64, pad_version) for u, v in spans], n_jobs)
        x = np.concatenate([r[0] for r in res])
        o = np.concatenate([r[1] for r in res])
        m = [t for r in res for t in r[2]]
        def _npy(t, x=x):
            with open(t, "wb") as f:
                np.save(f, x)
        _atomic_write(px, _npy)
        _atomic_write(pj, lambda t: t.write_text(json.dumps({"a": a, "b": b, "ok": o.tolist(), "meta": m}), encoding="utf-8"))
        el = time.perf_counter() - t0
        if el - last > 60 or j == len(parts) - 1:
            last = el
            print(f"  rendering {path.name}: part {j + 1}/{len(parts)} ({b:,}/{n:,} codes; {done_before} part(s) from an earlier "
                  f"session; {el / 60:.1f} min)", flush=True)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, 1, 64, 64))
    ok, meta = np.zeros(n, bool), []
    for j, (a, b) in enumerate(parts):
        mm[a:b] = np.load(pdir / f"part_{j:05d}.npy")
        info = json.loads((pdir / f"part_{j:05d}.json").read_text(encoding="utf-8"))
        ok[a:b] = info["ok"]
        meta += [tuple(t) for t in info["meta"]]
    mm.flush()
    del mm
    _atomic_write(side, lambda t: t.write_text(json.dumps({"key": key, "n": n, "ok": ok.tolist(), "meta": meta}), encoding="utf-8"))
    if os.environ.get("CIPHERQR_KEEP_RENDER_PARTS") == "1":
        (pdir / "COMPLETE").write_text(f"{n} codes in {len(parts)} parts", encoding="utf-8")
    else:
        for j in range(len(parts)):
            for suf in (".npy", ".json"):
                (pdir / f"part_{j:05d}{suf}").unlink(missing_ok=True)
        try:
            pdir.rmdir()
            pdir.parent.rmdir()
        except OSError:
            pass
    return np.load(path, mmap_mode="r"), ok, meta


def reliability_chunk(mats, n_dec=2):
    """Reliability features of clean renders with the first n_dec decoders (same as training)."""
    from . import decoders as D
    from .qrrender import RenderConfig, render
    decs = D.available_decoders()[:n_dec]
    cfg = RenderConfig(generator="matrix", module_px=4, border=4)
    out = []
    for m in mats:
        img = render(m, cfg)
        f = D.reliability_features(D.run_all(img, decs), img)
        out.append(f)
    return out


def verify_chunk(payloads, mats):
    from .pipeline import verify_payload_ground_truth
    return [verify_payload_ground_truth(p, m) if isinstance(p, str) else (False, None, None, None) for p, m in zip(payloads, mats)]


def robust_chunk(mats, payloads, kind, sev, seeds, n_dec=2):
    """Corrupt -> decode (same decoders as training) -> model inputs + reliability vectors."""
    from . import decoders as D
    from .extras import corrupt
    from .qrrender import RenderConfig, render, to_model_input
    decs = D.available_decoders()[:n_dec]
    cfg = RenderConfig(generator="matrix", module_px=4, border=4)
    X, got, exact, pays, rel = [], [], [], [], []
    for m, p, s in zip(mats, payloads, seeds):
        img = render(m, cfg)
        if kind != "none":
            img = corrupt(img, kind, sev, int(s))
        d = D.decode_strategy(img, decs, "all")
        X.append(to_model_input(img)[None])
        got.append(d["payload"] is not None)
        exact.append(d["payload"] == p)
        pays.append(d["payload"] or "")
        rel.append(D.reliability_vector(d["features"]))
    return np.stack(X).astype(np.float32), np.array(got), np.array(exact), pays, np.stack(rel)


def twins_chunk(df_chunk, n_variants, heldout, n_dec=2):
    from . import cfbench
    from . import decoders as D
    from .qrrender import to_model_input
    decs = D.available_decoders()[:n_dec]
    man, imgs = cfbench.build_twins(df_chunk, decs, n_variants=n_variants, heldout=heldout, include_semantic_changing=False,
                                    transform=to_model_input)
    return man, imgs
