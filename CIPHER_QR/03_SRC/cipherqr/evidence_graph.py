"""C5 — Cross-Modal Evidence Contradiction Graph (CECG).

Fixed-slot heterogeneous evidence graph per sample. Edge types distinguish a CONFIRMED contradiction
from an UNKNOWN relation (no trusted association with provenance) and from UNAVAILABLE evidence.
A brand–domain mismatch is only "contradicts" when a provenance-backed brand->domain association
exists AND the domain is not a known legitimate third-party service.
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODES = ["qr_image", "payload", "domain", "claimed_org", "context_text", "requested_action", "decoder_reliability",
         "availability"]
EDGE_TYPES = ["supports", "contradicts", "unknown", "unavailable", "unreliable", "related"]
F_DIM = 16

DEFAULT_BRAND_DOMAINS = {
    "paypal": ({"paypal.com", "paypal.me"}, "brand official site (manually verified list)"),
    "microsoft": ({"microsoft.com", "live.com", "office.com", "microsoftonline.com", "sharepoint.com"}, "brand official site"),
    "apple": ({"apple.com", "icloud.com"}, "brand official site"),
    "amazon": ({"amazon.com", "amazon.fr", "amazon.co.uk", "amazon.de"}, "brand official site"),
    "google": ({"google.com", "gmail.com", "youtube.com"}, "brand official site"),
    "facebook": ({"facebook.com", "fb.com", "meta.com"}, "brand official site"),
    "netflix": ({"netflix.com"}, "brand official site"),
    "dhl": ({"dhl.com", "dhl.de"}, "brand official site"),
}
THIRD_PARTY_LEGIT = {"docusign.net", "docusign.com", "adobesign.com", "mailchimp.com", "sendgrid.net", "bit.ly",
                     "qrco.de", "linktr.ee", "stripe.com", "paypal.me", "forms.office.com"}
ACTIONS = {"credential": r"(log ?in|sign ?in|verify|password|account|identifiant|mot de passe|connexion)",
           "payment": r"(pay|payment|invoice|facture|paiement|bitcoin|wallet|virement)",
           "urgency": r"(urgent|immediately|suspend|expire|24 ?h|dernier avis|imm[ée]diat)"}


def detect_brands(text: str) -> list[str]:
    t = (text or "").lower()
    return [b for b in DEFAULT_BRAND_DOMAINS if re.search(rf"\b{b}\b", t)]


def build_graph(s: dict, brand_domains=DEFAULT_BRAND_DOMAINS):
    """s: dict with keys p_visual, p_payload, p_context, payload, regdomain, context_text, rel (dict), mask(4)."""
    from .urlutils import lexical_features
    X = np.zeros((len(NODES), F_DIM), np.float32)
    E = []
    m = s["mask"]
    rel = s.get("rel", {}) or {}
    X[0, :3] = [m[0], s.get("p_visual", 0.5), rel.get("laplacian_var", 0) / 1e4]
    if m[1] and isinstance(s.get("payload"), str):
        lf = lexical_features(s["payload"])
        X[1, :10] = np.r_[1, s.get("p_payload", 0.5), np.log1p(lf[[0, 1, 2, 4, 7, 16, 23, 27]])]
        X[2, :4] = [1, lf[20], lf[26], lf[33]]
    txt = s.get("context_text") or ""
    brands = detect_brands(txt + " " + (s.get("payload") or ""))
    X[3, 0] = float(bool(brands))
    X[4, :3] = [m[2], s.get("p_context", 0.5), np.log1p(len(txt))]
    acts = [bool(re.search(p, txt.lower())) for p in ACTIONS.values()]
    X[5, :3] = acts
    X[6, :4] = [rel.get("agreement", 0), rel.get("success_rate", 0), rel.get("disagreement", 0), s.get("rel_hat", 0)]
    X[7, :4] = m
    for i, avail in [(0, m[0]), (1, m[1]), (4, m[2])]:
        if not avail:
            E.append((7, i, "unavailable"))
    if m[1]:
        E.append((6, 1, "unreliable" if rel.get("agreement", 1) < 1 or rel.get("disagreement", 0) else "supports"))
        rd = s.get("regdomain") or ""
        for b in brands:
            doms, prov = brand_domains[b]
            if not prov:
                E.append((3, 2, "unknown"))
            elif rd in doms:
                E.append((3, 2, "supports"))
            elif rd in THIRD_PARTY_LEGIT:
                E.append((3, 2, "unknown"))
            else:
                E.append((3, 2, "contradicts"))
        if not brands:
            E.append((3, 2, "unknown"))
    if m[2] and any(acts[:2]):
        E.append((5, 1, "related"))
    if m[0] and m[1]:
        agree = (s.get("p_visual", .5) >= .5) == (s.get("p_payload", .5) >= .5)
        E.append((0, 1, "supports" if agree else "unknown"))
    return X, E


def graph_tabular(X, E) -> np.ndarray:
    """Tabular contradiction baseline: node features + edge-type counts."""
    counts = np.zeros(len(EDGE_TYPES), np.float32)
    for _, _, t in E:
        counts[EDGE_TYPES.index(t)] += 1
    return np.r_[X.ravel(), counts]


def rule_based_score(s: dict, X, E) -> float:
    """Rule baseline: start from payload/visual evidence; contradictions raise, supports lower risk."""
    base = s.get("p_payload", 0.5) if s["mask"][1] else s.get("p_visual", 0.5) if s["mask"][0] else 0.5
    n_con = sum(t == "contradicts" for *_, t in E)
    n_sup = sum(t == "supports" for *_, t in E)
    n_unrel = sum(t == "unreliable" for *_, t in E)
    lo = np.log(base / (1 - base + 1e-9) + 1e-9) + 1.5 * n_con - 0.3 * n_sup
    lo = lo * (0.6 if n_unrel else 1.0)
    return float(1 / (1 + np.exp(-lo)))


class RelationalGAT(nn.Module):
    """Relation-aware graph attention over the fixed evidence slots (pure torch; PyG not required)."""

    def __init__(self, f=F_DIM, d=32, n_rel=len(EDGE_TYPES), layers=2):
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.W = nn.ParameterList([nn.Parameter(torch.randn(n_rel, d, d) * 0.1) for _ in range(layers)])
        self.att = nn.ParameterList([nn.Parameter(torch.randn(n_rel, 2 * d) * 0.1) for _ in range(layers)])
        self.self_loop = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, X, A):
        """X: (B,N,f); A: (B,R,N,N) adjacency per relation (dst<-src)."""
        h = F.relu(self.inp(X))
        for W, a, sl in zip(self.W, self.att, self.self_loop):
            msgs = torch.einsum("bnd,rde->brne", h, W)
            src = msgs.unsqueeze(2).expand(-1, -1, h.shape[1], -1, -1)
            dst = h.unsqueeze(1).unsqueeze(3).expand_as(src)
            e = F.leaky_relu(torch.einsum("brijd,rd->brij", torch.cat([dst, src], -1), a), 0.2)
            e = e.masked_fill(A == 0, -1e9)
            alpha = torch.softmax(e, dim=-1)
            alpha = alpha * (A > 0)
            agg = torch.einsum("brij,brjd->bid", alpha, msgs)
            h = F.relu(sl(h) + agg)
        g = torch.cat([h.mean(1), h.max(1).values], 1)
        return self.out(g).squeeze(-1), alpha


def to_tensors(graphs):
    X = torch.tensor(np.stack([g[0] for g in graphs]))
    A = torch.zeros(len(graphs), len(EDGE_TYPES), len(NODES), len(NODES))
    for b, (_, E) in enumerate(graphs):
        for s, d, t in E:
            A[b, EDGE_TYPES.index(t), d, s] = 1
    return X, A


def train_gat(graphs_tr, y_tr, graphs_va, y_va, epochs=30, lr=5e-3, seed=42):
    torch.manual_seed(seed)
    Xt, At = to_tensors(graphs_tr)
    Xv, Av = to_tensors(graphs_va)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    m = RelationalGAT()
    opt = torch.optim.Adam(m.parameters(), lr)
    best, state = 1e9, None
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(Xt[b], At[b])[0], yt[b]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.sigmoid(m(Xv, Av)[0]).numpy()
        vl = -np.mean(y_va * np.log(np.clip(pv, 1e-6, 1)) + (1 - y_va) * np.log(np.clip(1 - pv, 1e-6, 1)))
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    return m


@torch.no_grad()
def predict_gat(m, graphs):
    X, A = to_tensors(graphs)
    m.eval()
    logit, alpha = m(X, A)
    return torch.sigmoid(logit).numpy(), alpha.numpy()
