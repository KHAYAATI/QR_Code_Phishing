"""C6 — Risk-Constrained Progressive Evidence Acquisition (RC-PEA), and
N6 — Conformal Stopping (CS-PEA): stop as soon as the conformal prediction set is a singleton.

The detector is a single mask-conditioned model f(x, m): any evidence subset m can be scored, so
acquiring an action = switching mask bits on (and paying its measured cost). Policies are trained on
development data only; test labels are never consulted when choosing actions.

a* = argmax_a  E[ΔR_a | E_t] − λ·C(a),  stop if max ≤ 0 or budget exhausted.
"""
from __future__ import annotations

import itertools

import numpy as np

ACTIONS = {"decode_payload": (0, 1, 0), "visual_model": (1, 0, 0), "context_ocr": (0, 0, 1)}
ACTION_NAMES = list(ACTIONS)


def all_states(n=3):
    return [tuple(s) for s in itertools.product([0, 1], repeat=n)]


def state_key(s):
    return "".join(map(str, s))


def precompute_state_probs(predict_with_mask, n: int) -> dict:
    """p[state] for every evidence subset (cached once — mirrors a real system that runs each module once)."""
    out = {}
    for s in all_states():
        out[state_key(s)] = predict_with_mask(np.array([*s, 1], np.float32))
    return out


C_FN, C_FP, C_ABS = 10.0, 1.0, 0.3


def bayes_decision(p, c_fn=C_FN, c_fp=C_FP, c_abs=C_ABS):
    """Three-way Bayes decision on CALIBRATED p: 0=ALLOW, 1=BLOCK, 2=ABSTAIN."""
    p = np.asarray(p, float)
    costs = np.stack([c_fn * p, c_fp * (1 - p), np.full_like(p, c_abs)])
    return costs.argmin(0)


def bayes_risk(p, c_fn=C_FN, c_fp=C_FP, c_abs=C_ABS):
    p = np.asarray(p, float)
    return np.minimum(np.minimum(c_fn * p, c_fp * (1 - p)), c_abs)


def realized_loss(p, y, c_fn=C_FN, c_fp=C_FP, c_abs=C_ABS):
    d = bayes_decision(p, c_fn, c_fp, c_abs)
    y = np.asarray(y)
    return np.select([d == 0, d == 1], [c_fn * (y == 1), c_fp * (y == 0)], c_abs).astype(float)


def _avail(sample_avail, s):
    """Acquiring evidence that does not exist (e.g. no context) leaves the bit off."""
    return tuple(int(a and b) for a, b in zip(s, sample_avail))


def _useful(a, s, av):
    """Evidence known to be absent (free metadata, e.g. no text around the QR) is never purchased."""
    return _avail(av, tuple(max(x, y) for x, y in zip(s, ACTIONS[a]))) != s


class Policy:
    name = "base"

    def run(self, P, avail, costs, budget=np.inf, **kw):
        """Returns per-sample final state, cost, trace."""
        n = len(avail)
        finals, spent, traces = [], np.zeros(n), []
        for i in range(n):
            s, used, tr = (0, 0, 0), set(), []
            while True:
                a = self.choose(i, s, used, P, avail[i], costs, budget - spent[i], **kw)
                if a is None:
                    break
                used.add(a)
                spent[i] += costs[a]
                s = _avail(avail[i], tuple(max(x, y) for x, y in zip(s, ACTIONS[a])))
                tr.append(a)
            finals.append(s)
            traces.append(tr)
        p_final = np.array([P[state_key(s)][i] for i, s in enumerate(finals)])
        return {"p": p_final, "cost": spent, "states": finals, "traces": traces}


class FixedOrder(Policy):
    name = "fixed_order"

    def __init__(self, order=("decode_payload", "visual_model", "context_ocr")):
        self.order = order
        self.name = "fixed[" + ">".join(o.split("_")[0] for o in order) + "]"

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        for a in self.order:
            if a not in used and costs[a] <= remaining and _useful(a, s, av):
                return a
        return None


class RandomOrder(Policy):
    name = "random"

    def __init__(self, seed=0, k=None):
        self.rng = np.random.default_rng(seed)
        self.k = k

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        left = [a for a in ACTION_NAMES if a not in used and costs[a] <= remaining and _useful(a, s, av)]
        if not left or (self.k is not None and len(used) >= self.k):
            return None
        return left[self.rng.integers(len(left))]


class ConfidenceCascade(Policy):
    name = "confidence_cascade"

    def __init__(self, conf=0.9, order=("decode_payload", "visual_model", "context_ocr")):
        self.conf, self.order = conf, order
        self.name = f"{self.name}(c={conf},{order[0].split('_')[0]}-first)"

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        p = P[state_key(s)][i]
        if sum(s) and max(p, 1 - p) >= self.conf:
            return None
        return FixedOrder(self.order).choose(i, s, used, P, av, costs, remaining)


class EntropyCascade(ConfidenceCascade):
    name = "entropy_cascade"

    def __init__(self, h_max=0.4, **kw):
        super().__init__(**kw)
        self.h_max = h_max
        self.name = f"entropy_cascade(h={h_max},{self.order[0].split('_')[0]}-first)"

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        p = np.clip(P[state_key(s)][i], 1e-6, 1 - 1e-6)
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        if sum(s) and h <= self.h_max:
            return None
        return FixedOrder(self.order).choose(i, s, used, P, av, costs, remaining)


class VoIPolicy(Policy):
    """Learned value-of-information: regressor g(features(state), a) ≈ E[R(s) − R(s+a)], fitted on dev.
    lam trades risk reduction against cost; greedy=True uses the plug-in Bayes-risk estimate instead."""
    name = "learned_voi"

    def __init__(self, lam=1.0, c_fn=C_FN, c_fp=C_FP, c_abs=C_ABS, greedy=False):
        self.lam, self.c_fn, self.c_fp, self.c_abs, self.greedy = lam, c_fn, c_fp, c_abs, greedy
        self.models = {}
        if greedy:
            self.name = "cost_greedy_bayes"

    @staticmethod
    def feats(p, s, av):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.r_[p, -(p * np.log(p) + (1 - p) * np.log(1 - p)), np.asarray(s, float), np.asarray(av, float)]

    def fit(self, P_dev, y_dev, avail_dev):
        from sklearn.ensemble import HistGradientBoostingRegressor
        for a in ACTION_NAMES:
            X, T = [], []
            for s in all_states():
                k = state_key(s)
                for i in range(len(y_dev)):
                    s2 = _avail(avail_dev[i], tuple(max(x, y) for x, y in zip(s, ACTIONS[a])))
                    if s2 == s:
                        gain = 0.0
                    else:
                        gain = realized_loss(P_dev[k][i], y_dev[i], self.c_fn, self.c_fp, self.c_abs) - \
                            realized_loss(P_dev[state_key(s2)][i], y_dev[i], self.c_fn, self.c_fp, self.c_abs)
                    X.append(self.feats(P_dev[k][i], s, avail_dev[i]))
                    T.append(gain)
            self.models[a] = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(np.array(X), np.array(T))
        return self

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        best, ba = 0.0, None
        p = P[state_key(s)][i]
        for a in ACTION_NAMES:
            if a in used or costs[a] > remaining or not _useful(a, s, av):
                continue
            if self.greedy:
                gain = float(bayes_risk(p, self.c_fn, self.c_fp, self.c_abs)) / (1 + costs[a])
            else:
                gain = float(self.models[a].predict(self.feats(p, s, av)[None])[0])
            score = gain - self.lam * costs[a]
            if score > best:
                best, ba = score, a
        return ba


class ConformalStopping(Policy):
    """N6: acquire in VoI order until the Mondrian conformal set is a singleton; else continue/abstain."""
    name = "conformal_stopping"

    def __init__(self, qhat, base: Policy):
        self.qhat, self.base = qhat, base

    def choose(self, i, s, used, P, av, costs, remaining, **kw):
        if sum(s):
            k = state_key(s)
            q = self.qhat[k] if k in self.qhat else self.qhat
            p = P[k][i]
            in0, in1 = p <= q[0], (1 - p) <= q[1]
            if in0 != in1:
                return None
        return self.base.choose(i, s, used, P, av, costs, remaining, **kw)


def evaluate_policy(res, y, engine, avail_mask=None):
    from .metrics import classification, selective_decisions
    st = np.array([[*s, 1] for s in res["states"]], np.float32)
    d = engine.decide(res["p"], st)
    out = {**selective_decisions(y, d), "mean_cost": float(res["cost"].mean()),
           "p95_cost": float(np.quantile(res["cost"], 0.95)), "mean_n_actions": float(np.mean([len(t) for t in res["traces"]])),
           "auc": classification(y, res["p"]).get("roc_auc", float("nan"))}
    for a in ACTION_NAMES:
        out[f"freq_{a}"] = float(np.mean([a in t for t in res["traces"]]))
    return out


def pareto_front(rows, x="mean_cost", y="selective_risk"):
    pts = sorted(rows, key=lambda r: (r[x], r[y]))
    front, best = [], np.inf
    for r in pts:
        if r[y] < best:
            front.append(r)
            best = r[y]
    return front
