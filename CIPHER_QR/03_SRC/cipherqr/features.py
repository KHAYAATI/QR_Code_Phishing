"""Feature extraction: QR structural/metadata, pixel, URL lexical, char n-grams, hashed context text."""
from __future__ import annotations

import numpy as np

from .urlutils import lexical_features


_A = ("|6,18|6,22|6,26|6,30|6,34|6,22,38|6,24,42|6,26,46|6,28,50|6,30,54|6,32,58|6,34,62|6,26,46,66|6,26,48,70|"
      "6,26,50,74|6,30,54,78|6,30,56,82|6,30,58,86|6,34,62,90|6,28,50,72,94|6,26,50,74,98|6,30,54,78,102|"
      "6,28,54,80,106|6,32,58,84,110|6,30,58,86,114|6,34,62,90,118|6,26,50,74,98,122|6,30,54,78,102,126|"
      "6,26,52,78,104,130|6,30,56,82,108,134|6,34,60,86,112,138|6,30,58,86,114,142|6,34,62,90,118,146|"
      "6,30,54,78,102,126,150|6,24,50,76,102,128,154|6,28,54,80,106,132,158|6,32,58,84,110,136,162|"
      "6,26,54,82,110,138,166|6,30,58,86,114,142,170")
ALIGN = {i + 1: [int(x) for x in s.split(",")] if s else [] for i, s in enumerate(_A.split("|"))}


def function_pattern_mask(n: int) -> np.ndarray:
    """True where a module belongs to finder/separator/timing/format/alignment/version areas."""
    v = (n - 17) // 4
    m = np.zeros((n, n), bool)
    for r, c in [(0, 0), (0, n - 8), (n - 8, 0)]:
        m[r:r + 8, c:c + 8] = True
    m[6, :] = True
    m[:, 6] = True
    m[8, :9] = m[:9, 8] = True
    m[8, n - 8:] = True
    m[n - 8:, 8] = True
    if v >= 2:
        pos = ALIGN[v]
        for r in pos:
            for c in pos:
                if (r <= 8 and c <= 8) or (r <= 8 and c >= n - 9) or (r >= n - 9 and c <= 8):
                    continue
                m[r - 2:r + 3, c - 2:c + 3] = True
    if v >= 7:
        m[:6, n - 11:n - 8] = True
        m[n - 11:n - 8, :6] = True
    return m


def qr_structural_features(dark: np.ndarray) -> np.ndarray:
    """Decode-free metadata features of a module matrix (used by the metadata-only shortcut probe)."""
    n = dark.shape[0]
    fm = function_pattern_mask(n)
    data = dark[~fm]
    prof = [dark[:, max(c - 1, 0):c + 1][~fm[:, max(c - 1, 0):c + 1]].mean() for c in range(n - 1, 0, -2) if c != 6]
    prof = np.asarray(prof, float)
    h = np.abs(np.diff(dark.astype(int), axis=1)).mean()
    vv = np.abs(np.diff(dark.astype(int), axis=0)).mean()
    feats = [n, (n - 17) // 4, dark.mean(), data.mean(), data.std(), h, vv,
             prof[: len(prof) // 3].mean(), prof[len(prof) // 3: 2 * len(prof) // 3].mean(), prof[2 * len(prof) // 3:].mean(),
             prof.std(), np.corrcoef(np.arange(len(prof)), prof)[0, 1] if prof.std() > 0 else 0.0]
    return np.asarray(feats, np.float32)


STRUCT_NAMES = ["size", "version", "dark_ratio", "data_dark_ratio", "data_dark_std", "h_transitions", "v_transitions",
                "zigzag_density_right", "zigzag_density_mid", "zigzag_density_left", "zigzag_density_std",
                "zigzag_density_trend"]


def pixel_features(imgs64: np.ndarray, size: int = 32) -> np.ndarray:
    import cv2
    return np.stack([cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA).ravel() for x in imgs64]).astype(np.float32)


def lexical_matrix(urls) -> np.ndarray:
    return np.stack([lexical_features(u if isinstance(u, str) else "") for u in urls])


def char_tfidf(train_urls, ngram=(2, 5), max_features=100_000):
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char", ngram_range=ngram, max_features=max_features, sublinear_tf=True, min_df=2,
                        lowercase=True, dtype=np.float32)
    v.fit([u if isinstance(u, str) else "" for u in train_urls])
    return v


def char_tfidf_scalable(train_urls, ngram=(2, 5), n_features=2 ** 21, vocab_limit=100_000, max_features=200_000):
    """v1.4: an exact TF-IDF vocabulary over >1e5 URLs holds tens of millions of n-gram strings in RAM (several GB, minutes).
    Above `vocab_limit` training URLs the n-grams are hashed (no vocabulary) and re-weighted by IDF fitted on TRAIN only."""
    urls = [u if isinstance(u, str) else "" for u in train_urls]
    if len(urls) <= vocab_limit:
        return char_tfidf(urls, ngram, max_features)
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(HashingVectorizer(analyzer="char", ngram_range=ngram, n_features=n_features, alternate_sign=False,
                                           norm=None, lowercase=True, dtype=np.float32),
                         TfidfTransformer(sublinear_tf=True))
    pipe.fit(urls)
    return pipe


CHARSET = {c: i + 2 for i, c in enumerate(
    "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%ABCDEFGHIJKLMNOPQRSTUVWXYZ")}


def encode_chars(texts, max_len: int = 200) -> np.ndarray:
    out = np.zeros((len(texts), max_len), np.int64)
    for i, t in enumerate(texts):
        t = t if isinstance(t, str) else ""
        for j, ch in enumerate(t[:max_len]):
            out[i, j] = CHARSET.get(ch, 1)
    return out


def hashed_text(texts, dim: int = 512) -> np.ndarray:
    """Language-agnostic hashed char-3gram bag for OCR/context text (works for Latin, Arabic, Arabizi)."""
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 3), n_features=dim, alternate_sign=False, norm="l2")
    return hv.transform([t if isinstance(t, str) else "" for t in texts]).toarray().astype(np.float32)
