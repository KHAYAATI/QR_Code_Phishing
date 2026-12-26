"""Offline URL canonicalisation, registrable-domain extraction and payload typing.

Nothing here performs DNS, WHOIS or HTTP: payloads are inert strings.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from urllib.parse import SplitResult, parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import numpy as np

_TLD = None


def _tld():
    global _TLD
    if _TLD is None:
        import tldextract
        _TLD = tldextract.TLDExtract(suffix_list_urls=())
    return _TLD


PAYLOAD_TYPES = ["URL", "WIFI", "TEL", "SMS", "MAILTO", "GEO", "VCARD", "CRYPTO", "UPI", "EPC_PAYMENT", "TEXT", "EMPTY"]

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_DOMAINISH = re.compile(r"^(?:[a-z0-9\-_]+\.)+[a-z][a-z0-9\-]{1,62}(?::\d+)?(?:[/?#].*)?$", re.I)
_IPISH = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:[/?#].*)?$")


def payload_type(p: str | None) -> str:
    if p is None or not str(p).strip():
        return "EMPTY"
    s = str(p).strip()
    low = s.lower()
    if low.startswith(("http://", "https://", "ftp://")) or low.startswith("www."):
        return "URL"
    if low.startswith("wifi:"):
        return "WIFI"
    if low.startswith("tel:"):
        return "TEL"
    if low.startswith(("sms:", "smsto:")):
        return "SMS"
    if low.startswith("mailto:") or low.startswith("matmsg:"):
        return "MAILTO"
    if low.startswith("geo:"):
        return "GEO"
    if low.startswith("begin:vcard") or low.startswith("mecard:"):
        return "VCARD"
    if low.startswith(("bitcoin:", "ethereum:", "litecoin:")):
        return "CRYPTO"
    if low.startswith("upi:"):
        return "UPI"
    if low.startswith("bcd\n") or low.startswith("bcd\r\n"):
        return "EPC_PAYMENT"
    if not _SCHEME.match(s) and (_DOMAINISH.match(s) or _IPISH.match(s)) and " " not in s:
        return "URL"
    return "TEXT"


_AUTHORITY = re.compile(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*)://(?P<netloc>[^/?#]*)(?P<path>[^?#]*)"
                        r"(?:\?(?P<query>[^#]*))?(?:#(?P<frag>.*))?$", re.S)


def safe_urlsplit(s: str) -> SplitResult:
    """urlsplit that never raises (v1.5). Phishing feeds contain authorities that current Python patch releases reject —
    a bracketed non-IP host ('http://[evil.example]/x'), a non-numeric or out-of-range port. One such URL used to abort the
    loading of a whole corpus (PhreshPhish train: ValueError in urlsplit). The malformed authority parts are dropped
    (brackets, port); scheme, host, path and query are kept, so keys and lexical features stay defined."""
    try:
        sp = urlsplit(s)
        sp.port
        return sp
    except ValueError:
        pass
    m = _AUTHORITY.match(s)
    if not m:
        return SplitResult("http", "", s, "", "")
    host = m["netloc"].rpartition("@")[2].replace("[", "").replace("]", "").split(":", 1)[0]
    return SplitResult(m["scheme"].lower(), host, m["path"] or "", m["query"] or "", m["frag"] or "")


@lru_cache(maxsize=500_000)
def canonicalize(url: str) -> str:
    """Deterministic canonical form used for overlap/leakage auditing (not for navigation)."""
    s = unicodedata.normalize("NFKC", str(url).strip())
    if not _SCHEME.match(s):
        s = "http://" + s
    sp = safe_urlsplit(s)
    host = (sp.hostname or "").lower().rstrip(".")
    try:
        host = host.encode("idna").decode("ascii")
    except Exception:
        pass
    if host.startswith("www."):
        host = host[4:]
    port = sp.port
    netloc = host + (f":{port}" if port and port not in (80, 443) else "")
    path = re.sub(r"/{2,}", "/", unquote(sp.path or "/"))
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    q = urlencode(sorted(parse_qsl(sp.query, keep_blank_values=True)))
    return urlunsplit(("http", netloc, path, q, ""))


@lru_cache(maxsize=500_000)
def registrable_domain(url: str) -> str:
    c = canonicalize(url)
    host = safe_urlsplit(c).hostname or ""
    if _IPISH.match(host):
        return host
    e = _tld()(host)
    return f"{e.domain}.{e.suffix}" if e.suffix else (e.domain or host)


def hostname(url: str) -> str:
    return safe_urlsplit(canonicalize(url)).hostname or ""


SUSPICIOUS_WORDS = ["login", "signin", "verify", "account", "update", "secure", "bank", "confirm", "password",
                    "webscr", "cmd=", "paypal", "ebay", "apple", "microsoft", "office", "wallet", "invoice",
                    "free", "bonus", "lucky", "cgi", "admin", ".php", "redirect", "token"]
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
              "shorturl.at", "rb.gy", "tiny.cc", "qrco.de", "s.id"}

LEXICAL_NAMES = None


def lexical_features(url: str) -> np.ndarray:
    """34 lexical features (no network). Order given by LEXICAL_FEATURE_NAMES."""
    s = str(url)
    c = canonicalize(s)
    sp = safe_urlsplit(c)
    host = sp.hostname or ""
    rd = registrable_domain(s)
    sub = host[: -len(rd)].rstrip(".") if rd and host.endswith(rd) else ""
    path, q = sp.path or "", sp.query or ""
    low = s.lower()
    digits = sum(ch.isdigit() for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    probs = np.array([s.count(ch) for ch in set(s)], dtype=float) / max(len(s), 1)
    entropy = float(-(probs * np.log2(probs)).sum()) if len(s) else 0.0
    feats = [
        len(s), len(host), len(path), len(q), s.count("."), host.count("."), s.count("/"), s.count("-"),
        host.count("-"), s.count("@"), s.count("?"), s.count("="), s.count("&"), s.count("_"), s.count("~"),
        s.count("%"), digits, digits / max(len(s), 1), letters / max(len(s), 1), entropy,
        int(bool(_IPISH.match(host))), int(low.startswith("https")), int("//" in s[8:]),
        sub.count(".") + (1 if sub else 0), len(sub), len(rd), int(rd in SHORTENERS),
        sum(w in low for w in SUSPICIOUS_WORDS), int(any(ord(ch) > 127 for ch in s)), int("xn--" in host),
        max((len(t) for t in re.split(r"[./\-_?=&]", s)), default=0),
        int(bool(re.search(r"\.(exe|apk|zip|scr|js|bin)(\?|$)", low))), path.count("/"),
        int(bool(re.search(r"(paypal|apple|amazon|microsoft|google|facebook|netflix|bank)", sub + path.lower()))),
    ]
    return np.asarray(feats, dtype=np.float32)


LEXICAL_FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "n_dot", "host_n_dot", "n_slash", "n_hyphen", "host_n_hyphen",
    "n_at", "n_qmark", "n_eq", "n_amp", "n_underscore", "n_tilde", "n_pct", "n_digit", "digit_ratio",
    "letter_ratio", "char_entropy", "is_ip", "is_https_literal", "double_slash_in_path", "n_subdomain_levels",
    "subdomain_len", "regdomain_len", "is_shortener", "n_suspicious_words", "has_non_ascii", "has_punycode",
    "longest_token", "risky_extension", "path_depth", "brand_in_sub_or_path",
]
