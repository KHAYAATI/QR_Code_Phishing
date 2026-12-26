"""C3 — Decoder Reliability Intelligence (DRI).

Standardised offline adapters for ZXing-C++, OpenCV QRCodeDetector, OpenCV WeChatQR and PyZbar,
reliability features, decoding strategies, and a learned extraction-reliability estimator.

Decoder agreement measures confidence in *payload extraction*, never phishing legitimacy.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .urlutils import payload_type


@dataclass
class DecodeResult:
    decoder_id: str
    success: bool
    payload: str | None
    payload_type: str
    latency_ms: float
    bbox: list | None = None
    error: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


class ZXingAdapter:
    id = "zxing_cpp"

    def __init__(self):
        import zxingcpp
        self.z = zxingcpp

    def __call__(self, img):
        t = time.perf_counter()
        try:
            r = self.z.read_barcodes(_gray(img), formats=self.z.BarcodeFormat.QRCode)
            dt = (time.perf_counter() - t) * 1e3
            if r and r[0].valid:
                p = r[0].position
                bbox = [[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                        [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]]
                return DecodeResult(self.id, True, r[0].text, payload_type(r[0].text), dt, bbox,
                                    meta={"ec_level": str(r[0].ec_level), "n_found": len(r),
                                          "version": getattr(r[0], "version", None)})
            return DecodeResult(self.id, False, None, "EMPTY", dt, error="not_found")
        except Exception as e:
            return DecodeResult(self.id, False, None, "EMPTY", (time.perf_counter() - t) * 1e3, error=type(e).__name__)


class OpenCVAdapter:
    id = "opencv"

    def __init__(self):
        self.d = cv2.QRCodeDetector()

    def __call__(self, img):
        t = time.perf_counter()
        try:
            txt, pts, _ = self.d.detectAndDecode(_gray(img))
            dt = (time.perf_counter() - t) * 1e3
            if txt:
                return DecodeResult(self.id, True, txt, payload_type(txt), dt,
                                    pts.reshape(-1, 2).tolist() if pts is not None else None)
            return DecodeResult(self.id, False, None, "EMPTY", dt,
                                error="detected_not_decoded" if pts is not None else "not_found")
        except Exception as e:
            return DecodeResult(self.id, False, None, "EMPTY", (time.perf_counter() - t) * 1e3, error=type(e).__name__)


class WeChatAdapter:
    id = "opencv_wechat"

    def __init__(self, model_dir: str | None = None):
        if model_dir:
            import os
            f = lambda n: os.path.join(model_dir, n)
            self.d = cv2.wechat_qrcode_WeChatQRCode(f("detect.prototxt"), f("detect.caffemodel"),
                                                    f("sr.prototxt"), f("sr.caffemodel"))
        else:
            self.d = cv2.wechat_qrcode_WeChatQRCode()

    def __call__(self, img):
        t = time.perf_counter()
        try:
            res, pts = self.d.detectAndDecode(_gray(img))
            dt = (time.perf_counter() - t) * 1e3
            if res and res[0]:
                return DecodeResult(self.id, True, res[0], payload_type(res[0]), dt,
                                    np.asarray(pts[0]).reshape(-1, 2).tolist() if len(pts) else None)
            return DecodeResult(self.id, False, None, "EMPTY", dt, error="not_found")
        except Exception as e:
            return DecodeResult(self.id, False, None, "EMPTY", (time.perf_counter() - t) * 1e3, error=type(e).__name__)


class PyZbarAdapter:
    id = "pyzbar"

    def __init__(self):
        from pyzbar import pyzbar
        self.z = pyzbar

    def __call__(self, img):
        t = time.perf_counter()
        try:
            r = self.z.decode(_gray(img), symbols=[self.z.ZBarSymbol.QRCODE])
            dt = (time.perf_counter() - t) * 1e3
            if r:
                txt = r[0].data.decode("utf-8", "replace")
                return DecodeResult(self.id, True, txt, payload_type(txt), dt, meta={"quality": r[0].quality})
            return DecodeResult(self.id, False, None, "EMPTY", dt, error="not_found")
        except Exception as e:
            return DecodeResult(self.id, False, None, "EMPTY", (time.perf_counter() - t) * 1e3, error=type(e).__name__)


def available_decoders(include_pyzbar: bool = True) -> list:
    out = []
    for cls in (ZXingAdapter, OpenCVAdapter, WeChatAdapter, PyZbarAdapter):
        if cls is PyZbarAdapter and not include_pyzbar:
            continue
        try:
            dec = cls()
            dec(np.full((64, 64), 255, np.uint8))
            out.append(dec)
        except Exception:
            pass
    return out


DECODER_ORDER = ["zxing_cpp", "opencv_wechat", "opencv", "pyzbar"]


def image_quality_features(img: np.ndarray) -> np.ndarray:
    g = _gray(img).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    hist = np.histogram(g, 32, (0, 255))[0].astype(float)
    hist /= hist.sum() + 1e-9
    bimod = hist[:8].sum() + hist[-8:].sum()
    return np.array([lap, g.mean() / 255, g.std() / 255, bimod, float(min(g.shape)),
                     float((g < 128).mean())], np.float32)


QUALITY_NAMES = ["laplacian_var", "mean_int", "std_int", "bimodality", "min_side", "dark_ratio"]


def run_all(img: np.ndarray, decoders: list) -> list[DecodeResult]:
    return [d(img) for d in decoders]


def reliability_features(results: list[DecodeResult], img: np.ndarray | None = None) -> dict:
    succ = [r for r in results if r.success]
    cnt = Counter(r.payload for r in succ)
    top, top_n = (cnt.most_common(1)[0] if cnt else (None, 0))
    f = {
        "n_decoders": len(results), "n_success": len(succ), "success_rate": len(succ) / max(len(results), 1),
        "n_distinct_payloads": len(cnt), "agreement": top_n / max(len(succ), 1) if succ else 0.0,
        "disagreement": int(len(cnt) > 1), "consensus_payload": top,
        "consensus_type": payload_type(top) if top else "EMPTY",
        "total_latency_ms": float(sum(r.latency_ms for r in results)),
    }
    for r in results:
        f[f"ok_{r.decoder_id}"] = int(r.success)
    if img is not None:
        f.update(dict(zip(QUALITY_NAMES, image_quality_features(img).tolist())))
    return f


def decode_strategy(img: np.ndarray, decoders: list, strategy: str = "sequential", reliability_model=None,
                    stop_agreement: int = 2) -> dict:
    """Strategies compared in C3: single | majority | sequential | learned | all."""
    order = sorted(decoders, key=lambda d: DECODER_ORDER.index(d.id) if d.id in DECODER_ORDER else 99)
    if strategy == "single":
        res = [order[0](img)]
    elif strategy in ("all", "majority", "learned"):
        res = run_all(img, order)
    elif strategy == "sequential":
        res = []
        for d in order:
            res.append(d(img))
            ok = Counter(r.payload for r in res if r.success)
            if ok and ok.most_common(1)[0][1] >= min(stop_agreement, len(order)):
                break
    else:
        raise ValueError(strategy)
    f = reliability_features(res, img)
    payload = f["consensus_payload"]
    if strategy == "single":
        payload = res[0].payload
    rel = f["agreement"] * f["success_rate"]
    if strategy == "learned" and reliability_model is not None:
        rel = float(reliability_model.predict_proba(reliability_vector(f)[None])[0, 1])
    return {"payload": payload, "reliability": rel, "features": f, "results": [r.to_dict() for r in res],
            "n_calls": len(res)}


REL_VEC_KEYS = ["n_success", "success_rate", "n_distinct_payloads", "agreement", "disagreement",
                "ok_zxing_cpp", "ok_opencv", "ok_opencv_wechat", "ok_pyzbar", *QUALITY_NAMES]


def reliability_vector(f: dict) -> np.ndarray:
    return np.array([float(f.get(k, 0) or 0) for k in REL_VEC_KEYS], np.float32)


def train_reliability_estimator(feature_dicts: list[dict], correct: np.ndarray, seed: int = 42):
    """Learns P(extracted payload == ground-truth payload | reliability features). Dev data only."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.stack([reliability_vector(f) for f in feature_dicts])
    y = np.asarray(correct).astype(int)
    if len(np.unique(y)) < 2:
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="prior").fit(X, y)
    return HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(X, y)
