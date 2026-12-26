"""Baselines: classical ML, URL char-CNN, visual CNN, fusion baselines; generic torch trainer."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def classical_zoo(seed: int = 42, n_jobs: int = 2) -> dict:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from sklearn.svm import LinearSVC
    zoo = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "MultinomialNB": make_pipeline(MinMaxScaler(), MultinomialNB()),
        "LinearSVM": make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(dual="auto", max_iter=5000), cv=3)),
        "RandomForest": RandomForestClassifier(300, n_jobs=n_jobs, random_state=seed, min_samples_leaf=2),
        "ExtraTrees": ExtraTreesClassifier(300, n_jobs=n_jobs, random_state=seed, min_samples_leaf=2),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=seed)),
    }
    try:
        from xgboost import XGBClassifier
        zoo["XGBoost"] = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9,
                                       colsample_bytree=0.8, n_jobs=n_jobs, random_state=seed, eval_metric="logloss")
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        zoo["LightGBM"] = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9,
                                         colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs, verbose=-1)
    except Exception:
        pass
    try:
        from catboost import CatBoostClassifier
        zoo["CatBoost"] = CatBoostClassifier(iterations=400, depth=6, verbose=0, random_seed=seed, thread_count=n_jobs)
    except Exception:
        pass
    return zoo


def fit_predict_proba(model, Xtr, ytr, Xs: list):
    t = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t
    outs = []
    for X in Xs:
        t = time.perf_counter()
        outs.append(model.predict_proba(X)[:, 1])
    return outs, {"fit_s": fit_s, "predict_ms_per_sample": (time.perf_counter() - t) * 1e3 / max(len(Xs[-1]), 1)}


class CharCNN(nn.Module):
    """URL/payload encoder (Zhang et al.-style char CNN, lightweight)."""

    def __init__(self, vocab=96, emb=32, ch=96, out=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, ch, k, padding=k // 2) for k in (3, 5, 7)])
        self.proj = nn.Linear(3 * ch, out)
        self.out_dim = out

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([F.adaptive_max_pool1d(F.relu(c(e)), 1).squeeze(-1) for c in self.convs], 1)
        return F.relu(self.proj(h))


class CharTransformer(nn.Module):
    """Lightweight Transformer encoder over URL characters (trained from scratch; no download)."""

    def __init__(self, vocab=96, d=64, heads=4, layers=2, max_len=200, out=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.proj = nn.Linear(d, out)
        self.out_dim = out

    def forward(self, x):
        pad = x == 0
        h = self.tr(self.emb(x) + self.pos[:, : x.shape[1]], src_key_padding_mask=pad)
        h = h.masked_fill(pad[..., None], 0).sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1)
        return F.relu(self.proj(h))


def pretrained_text_embeddings(texts, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", bs=64, device="cpu"):
    """Frozen multilingual MiniLM / XLM-R embeddings (requires transformers + model download)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok([t if isinstance(t, str) else "" for t in texts[i:i + bs]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            h = mdl(**b).last_hidden_state
            m = b["attention_mask"][..., None]
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(out)


class VisualCNN(nn.Module):
    """Small CNN for 64x64 grayscale QR inputs (fits 6 GB GPUs and CPUs)."""

    def __init__(self, out=128, width=32):
        super().__init__()
        w = width
        self.f = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.proj = nn.Linear(4 * w, out)
        self.out_dim = out

    def forward(self, x):
        return F.relu(self.proj(self.f(x).flatten(1)))


def torchvision_backbone(name: str = "resnet18", out=128):
    """Optional ImageNet backbones (ResNet18/MobileNetV3/EfficientNet-B0) when torchvision is installed."""
    import torchvision.models as tvm
    m = {"resnet18": tvm.resnet18, "mobilenet_v3_small": tvm.mobilenet_v3_small, "efficientnet_b0": tvm.efficientnet_b0}[name](weights=None)
    if name == "resnet18":
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        m.fc = nn.Linear(512, out)
    else:
        first = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, first.out_channels, first.kernel_size, first.stride, first.padding, bias=False)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, out)
    m.out_dim = out
    return m


class Head(nn.Module):
    def __init__(self, enc, d=None):
        super().__init__()
        self.enc = enc
        self.fc = nn.Linear(d or enc.out_dim, 1)

    def forward(self, x):
        return self.fc(self.enc(x)).squeeze(-1)


_DEVICE_CACHE = {}


def clear_device_cache():
    _DEVICE_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cache_budget(device):
    import os
    gb = os.environ.get("CIPHERQR_DEVICE_CACHE_GB")
    if gb:
        return int(float(gb) * 2**30)
    if device == "cuda" and torch.cuda.is_available():
        return int(0.45 * torch.cuda.get_device_properties(0).total_memory)
    return 2 * 2**30


def _cached_tensor(X, device):
    """The whole array as a tensor on the device, or None when X is not a read-only render (or does not fit)."""
    import os
    mode = os.environ.get("CIPHERQR_DEVICE_CACHE", "1")
    if mode == "0" or (device != "cuda" and mode != "force"):
        return None
    hit = _DEVICE_CACHE.get(id(X))
    if hit is not None:
        return hit[1]
    base = getattr(X, "a", X)
    rows = getattr(X, "rows", None) if base is not X else None
    is_mm = isinstance(base, np.memmap)
    is_const = isinstance(base, np.ndarray) and base.ndim >= 2 and base.strides[0] == 0 and rows is not None
    if not (is_mm or is_const):
        return None
    n = len(rows) if rows is not None else len(base)
    nbytes = int(n * int(np.prod(base.shape[1:])) * base.dtype.itemsize) if is_mm else 0
    budget = _cache_budget(device)
    if nbytes > budget:
        return None
    while _DEVICE_CACHE and sum(v[2] for v in _DEVICE_CACHE.values()) + nbytes > budget:
        _DEVICE_CACHE.pop(next(iter(_DEVICE_CACHE)))
    try:
        if is_const:
            t = torch.from_numpy(np.array(base[:1])).to(device).expand(n, *base.shape[1:])
        elif rows is None:
            t = torch.from_numpy(np.array(base)).to(device)
        else:
            o = np.argsort(rows, kind="stable")
            a = np.array(base[np.asarray(rows)[o]])
            t = torch.from_numpy(a[np.argsort(o, kind="stable")]).to(device)
    except RuntimeError:
        clear_device_cache()
        return None
    _DEVICE_CACHE[id(X)] = (X, t, nbytes)
    return t


def to_batch(X, idx, device):
    """Index a numpy array / memmap, convert uint8 images to float in [0,1], move to device (non-blocking on CUDA)."""
    c = _cached_tensor(X, device)
    if c is not None:
        t = c[torch.as_tensor(np.asarray(idx), dtype=torch.long, device=c.device)]
        if t.dtype == torch.uint8:
            t = t.float().div_(255.0)
        elif t.dtype in (torch.int16, torch.int32):
            t = t.long()
        return t.contiguous()
    a = np.asarray(X[np.sort(idx)] if isinstance(X, np.memmap) else X[idx])
    if isinstance(X, np.memmap):
        a = a[np.argsort(np.argsort(idx))]
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.dtype == torch.uint8:
        t = t.float().div_(255.0)
    elif t.dtype in (torch.int16, torch.int32):
        t = t.long()
    if device == "cuda":
        t = t.pin_memory().to(device, non_blocking=True)
    else:
        t = t.to(device)
    return t


def train_torch(model, Xtr, ytr, Xva, yva, epochs=5, bs=128, lr=2e-3, device="cpu", seed=42, pos_weight=None,
                patience=3, amp_dtype=None, log=None):
    """Generic binary trainer with early stopping on validation NLL, grad clipping, optional AMP."""
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ytr_t = torch.as_tensor(np.asarray(ytr), dtype=torch.float32)
    pw = torch.tensor([pos_weight], device=device) if pos_weight else None
    best, best_state, bad, hist = 1e9, None, 0, []
    use_amp = amp_dtype is not None and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr_t))
        tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb, yb = to_batch(Xtr, b.numpy(), device), ytr_t[b].to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(b)
        sched.step()
        pv = predict_torch(model, Xva, device=device)
        pv = np.clip(pv.astype(np.float64), 1e-6, 1 - 1e-6)
        yv = np.asarray(yva, np.float64)
        vl = float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))
        hist.append({"epoch": ep, "train_loss": tl / len(perm), "val_nll": vl})
        if log:
            log(hist[-1])
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_torch(model, X, bs=512, device="cpu"):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(to_batch(X, np.arange(i, min(i + bs, len(X))), device))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def late_fusion(probs: list[np.ndarray], weights=None):
    P = np.vstack(probs)
    w = np.ones(len(probs)) / len(probs) if weights is None else np.asarray(weights) / np.sum(weights)
    return (w[:, None] * P).sum(0)


def fit_fusion_weights(probs_val: list[np.ndarray], y_val) -> np.ndarray:
    """Weighted probability fusion, weights chosen on validation by NLL grid search."""
    from itertools import product
    best, bw = 1e9, None
    grid = np.linspace(0, 1, 11)
    for w in product(grid, repeat=len(probs_val)):
        if sum(w) == 0:
            continue
        p = np.clip(late_fusion(probs_val, w), 1e-6, 1 - 1e-6)
        nll = -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))
        if nll < best:
            best, bw = nll, np.asarray(w)
    return bw


def stacking(probs_val: list[np.ndarray], y_val):
    from sklearn.linear_model import LogisticRegression
    Z = np.vstack(probs_val).T
    return LogisticRegression(max_iter=1000).fit(np.log(np.clip(Z, 1e-6, 1)) - np.log(np.clip(1 - Z, 1e-6, 1)), y_val)
