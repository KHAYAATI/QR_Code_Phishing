"""C4 — Counterfactual Invariant Multimodal Learning (CIML) with reliability-aware fusion.

Branches: A visual-risk, B quality/decoder-reliability, C payload (char-CNN), D context text (hashed),
E metadata/evidence-availability. Missing modalities are zeroed AND flagged by masks; training applies
random modality dropout (missing-modality training).

L = L_cls + λ_inv·L_inv + λ_con·L_supcon + λ_rel·L_rel + λ_mc·L_mc (+ optional Group-DRO weighting)
* L_inv acts ONLY on the risk representation h_risk (never on the quality branch, whose job is to see rendering);
* L_rel trains the quality branch to predict extraction correctness;
* L_mc (modality consistency) aligns visual-risk and payload embeddings for semantic-preserving pairs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import CharCNN, VisualCNN

MODALITIES = ["image", "payload", "context", "meta"]


class CIPHERNet(nn.Module):
    def __init__(self, d=128, ctx_dim=512, meta_dim=8, rel_dim=15, use_quality_sep=True):
        super().__init__()
        self.vis_risk = VisualCNN(d)
        self.vis_quality = VisualCNN(32, width=16) if use_quality_sep else None
        self.rel = nn.Sequential(nn.Linear(rel_dim + (32 if use_quality_sep else 0), 32), nn.ReLU(), nn.Linear(32, 32))
        self.rel_head = nn.Linear(32, 1)
        self.pay = CharCNN(out=d)
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, d), nn.ReLU())
        self.meta = nn.Sequential(nn.Linear(meta_dim + len(MODALITIES), 32), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(32 + len(MODALITIES), 4), nn.Sigmoid())
        self.cls = nn.Sequential(nn.Linear(3 * d + 32 + 32, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.d = d

    def forward(self, batch, return_all=False):
        mask = batch["mask"]
        h_risk = self.vis_risk(batch["img"]) * mask[:, :1]
        q_in = [batch["rel"]]
        if self.vis_quality is not None:
            q_in.append(self.vis_quality(batch["img"]) * mask[:, :1])
        h_rel = F.relu(self.rel(torch.cat(q_in, 1)))
        h_pay = self.pay(batch["chars"]) * mask[:, 1:2]
        h_ctx = self.ctx(batch["ctx"]) * mask[:, 2:3]
        h_meta = self.meta(torch.cat([batch["meta"], mask], 1))
        g = self.gate(torch.cat([h_rel, mask], 1))
        rel_p = torch.sigmoid(self.rel_head(h_rel))
        z = torch.cat([h_risk * g[:, :1], h_pay * g[:, 1:2] * rel_p, h_ctx * g[:, 2:3], h_meta * g[:, 3:4], h_rel], 1)
        logit = self.cls(z).squeeze(-1)
        if return_all:
            return {"logit": logit, "h_risk": h_risk, "h_pay": h_pay, "rel_logit": self.rel_head(h_rel).squeeze(-1),
                    "gates": g}
        return logit


def supcon_loss(z, y, tau=0.2):
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    n = len(z)
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    pos = (y[:, None] == y[None, :]) & ~eye
    logprob = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    denom = pos.sum(1).clamp(min=1)
    return -(logprob * pos).sum(1).div(denom).mean()


def make_batch(idx, data, device, drop_p=0.0, rng=None):
    from .models import to_batch
    b = {k: to_batch(v, idx, device) for k, v in data.items() if k not in ("y", "rel_target", "group")}
    if drop_p > 0:
        rng = rng or np.random.default_rng()
        drop = torch.as_tensor(rng.random((len(idx), len(MODALITIES))) < drop_p, device=device)
        drop[:, 3] = False
        keep_one = drop[:, :3].all(1)
        drop[keep_one, 1] = False
        b["mask"] = b["mask"] * (~drop).float()
    return b


def train_ciml(data_tr, data_va, cf_pairs=None, lam_inv=1.0, lam_con=0.1, lam_rel=0.2, lam_mc=0.0, group_dro=False,
               modality_dropout=0.3, use_quality_sep=True, epochs=5, bs=128, lr=2e-3, device="cpu", seed=42, log=None):
    """cf_pairs: dict with 'img_a','img_b' (semantic-preserving twins) + aligned other inputs for L_inv/L_mc."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = CIPHERNet(meta_dim=data_tr["meta"].shape[1], rel_dim=data_tr["rel"].shape[1],
                    ctx_dim=data_tr["ctx"].shape[1], use_quality_sep=use_quality_sep).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    y_tr = torch.as_tensor(data_tr["y"], dtype=torch.float32)
    groups = data_tr.get("group")
    n_groups = int(groups.max()) + 1 if groups is not None else 1
    q = torch.ones(n_groups) / n_groups
    best, state, hist, bad = 1e9, None, [], 0
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(y_tr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            b = make_batch(idx, data_tr, device, modality_dropout, rng)
            out = net(b, return_all=True)
            yb = y_tr[idx].to(device)
            per = F.binary_cross_entropy_with_logits(out["logit"], yb, reduction="none")
            if group_dro and groups is not None:
                g = torch.as_tensor(groups[idx]).long()
                gl = torch.zeros(n_groups).index_add_(0, g, per.detach().cpu()) / torch.bincount(g, minlength=n_groups).clamp(min=1)
                q = q * torch.exp(0.01 * gl)
                q = q / q.sum()
                loss = (per * q[g].to(device) * n_groups).mean()
            else:
                loss = per.mean()
            if lam_con > 0 and len(idx) > 4:
                loss = loss + lam_con * supcon_loss(torch.cat([out["h_risk"], out["h_pay"]], 1), yb)
            if lam_rel > 0 and "rel_target" in data_tr:
                rt = torch.as_tensor(data_tr["rel_target"][idx], dtype=torch.float32, device=device)
                loss = loss + lam_rel * F.binary_cross_entropy_with_logits(out["rel_logit"], rt)
            if cf_pairs is not None and (lam_inv > 0 or lam_mc > 0):
                j = rng.integers(0, len(cf_pairs["img_a"]), min(bs, len(cf_pairs["img_a"])))
                from .models import to_batch
                ha = net.vis_risk(to_batch(cf_pairs["img_a"], j, device))
                hb = net.vis_risk(to_batch(cf_pairs["img_b"], j, device))
                if lam_inv > 0:
                    loss = loss + lam_inv * (ha - hb).pow(2).sum(1).mean() / net.d
                if lam_mc > 0 and "chars" in cf_pairs:
                    hp = net.pay(to_batch(cf_pairs["chars"], j, device))
                    loss = loss + lam_mc * (1 - F.cosine_similarity(ha, hp.detach()).mean())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        pv = predict_ciml(net, data_va, device)
        yv = data_va["y"]
        vl = float(-np.mean(yv * np.log(np.clip(pv, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-6, 1))))
        hist.append({"epoch": ep, "val_nll": vl})
        if log:
            log(hist[-1])
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    if state:
        net.load_state_dict(state)
    return net, hist


@torch.no_grad()
def predict_ciml(net, data, device="cpu", bs=512, mask_override=None):
    net.eval()
    n = len(data["y"]) if "y" in data else len(data["img"])
    out = []
    for i in range(0, n, bs):
        idx = np.arange(i, min(i + bs, n))
        b = make_batch(idx, data, device)
        if mask_override is not None:
            b["mask"] = b["mask"] * torch.as_tensor(mask_override, dtype=torch.float32, device=device)
        out.append(torch.sigmoid(net(b)).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def risk_embedding(net, imgs, device="cpu", bs=512):
    net.eval()
    from .models import to_batch
    return np.concatenate([net.vis_risk(to_batch(imgs, np.arange(i, min(i + bs, len(imgs))), device)).cpu().numpy()
                           for i in range(0, len(imgs), bs)])
