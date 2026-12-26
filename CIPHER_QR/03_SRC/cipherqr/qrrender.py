"""Deterministic QR encoding and rendering G(U, Z) used by CF-QRBench and loaders."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RenderConfig:
    generator: str = "segno"
    error: str = "L"
    version: int | None = None
    mask: int | None = None
    module_px: int = 5
    border: int = 4
    fg: tuple = (0, 0, 0)
    bg: tuple = (255, 255, 255)
    jpeg_quality: int | None = None
    blur_sigma: float = 0.0
    out_size: int | None = None

    def id(self) -> str:
        return hashlib.sha1(repr(asdict(self)).encode()).hexdigest()[:12]

    def to_dict(self):
        return asdict(self)


def encode_matrix(payload: str, cfg: RenderConfig) -> np.ndarray:
    """Return boolean module matrix (True = dark) WITHOUT quiet zone."""
    if cfg.generator == "segno":
        import segno
        q = segno.make_qr(payload, error=cfg.error.lower(), version=cfg.version, mask=cfg.mask, boost_error=False)
        return np.array(list(q.matrix_iter(border=0)), dtype=bool)
    if cfg.generator == "qrcode":
        import qrcode
        ec = {"L": qrcode.constants.ERROR_CORRECT_L, "M": qrcode.constants.ERROR_CORRECT_M,
              "Q": qrcode.constants.ERROR_CORRECT_Q, "H": qrcode.constants.ERROR_CORRECT_H}[cfg.error]
        q = qrcode.QRCode(version=cfg.version, error_correction=ec, border=0, mask_pattern=cfg.mask)
        q.add_data(payload)
        q.make(fit=cfg.version is None)
        return np.array(q.get_matrix(), dtype=bool)
    raise ValueError(cfg.generator)


def render(mat_dark: np.ndarray, cfg: RenderConfig) -> np.ndarray:
    """Modules -> BGR uint8 image with style factors Z."""
    m = np.pad(mat_dark.astype(bool), cfg.border, constant_values=False)
    img = np.empty((*m.shape, 3), np.uint8)
    img[m] = cfg.fg[::-1]
    img[~m] = cfg.bg[::-1]
    img = cv2.resize(img, None, fx=cfg.module_px, fy=cfg.module_px, interpolation=cv2.INTER_NEAREST)
    if cfg.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), cfg.blur_sigma)
    if cfg.out_size:
        img = cv2.resize(img, (cfg.out_size, cfg.out_size), interpolation=cv2.INTER_AREA)
    if cfg.jpeg_quality:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def make_qr(payload: str, cfg: RenderConfig) -> tuple[np.ndarray, np.ndarray]:
    mat = encode_matrix(payload, cfg)
    return mat, render(mat, cfg)


def trad_matrix_to_dark(m: np.ndarray) -> np.ndarray:
    """Trad & Chehab arrays: 1 = light, 0 = dark (verified on finder patterns)."""
    return ~(np.asarray(m) > 0)


def qr_version_from_size(n: int) -> int:
    return (n - 17) // 4


def to_model_input(img: np.ndarray, size: int = 64) -> np.ndarray:
    """Common visual pre-processing for every corpus: grayscale, tight crop to symbol, square resize, [0,1]."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(th)
    if len(xs):
        g = g[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    return (cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
