"""OI pipeline (Lecture 2, BOOST): start at p = 0 and repeat AUDIT / update.

No loss is minimised over the predictor. Each round an auditor searches for a test whose
discrete derivative d(x, p) in [-1, 1] satisfies |E[d (y - p)]| > eps. If one exists,
p <- clip(p + eps * sign * d); if none does, the audit returns PASS and p is returned.

Tests available each round (those needed for loss minimisation, Proposition 1.2):
  self       d = 1 - 2p            (the loss of p itself, squared loss)
  auditor    d = tanh(g(x))        (the loss of h = (1 - d) / 2 for h in a model class)
"""
import time
import numpy as np
import torch
from torch import nn
from .erm import net
from .metrics import log_loss

def find_test(x, r, width, seed, epochs=2):
    """Weak learner: maximise E[d(x) r] over d = tanh(g(x)). width=0 means linear."""
    torch.manual_seed(seed)
    g = net(x.shape[1], width, depth=1 if width else 0)
    opt = torch.optim.Adam(g.parameters(), lr=0.03)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            (-(torch.tanh(g(x[i]).squeeze(1)) * r[i]).mean()).backward()
            opt.step()
    return g

@torch.no_grad()
def apply_test(g, x):
    return torch.tanh(g(x).squeeze(1))

def train_oi(train, val, seed=0, width=16, eps=0.02, fresh=False, max_rounds=400):
    """fresh=False: reuse all training data every round.
    fresh=True: give each round its own slice (Theorem 2.6), cycling if data runs out."""
    torch.manual_seed(seed)
    start = time.perf_counter()
    x, y = torch.from_numpy(train.x), torch.from_numpy(train.y)
    xv = torch.from_numpy(val.x)
    p, pv = torch.zeros(len(y)), torch.zeros(len(val.y))
    order = torch.randperm(len(y))
    chunks = order.split(max(len(y) // 20, 500)) if fresh else [order]
    steps, history, seen, passed = [], [], 0, False
    for t in range(max_rounds):
        i = chunks[t % len(chunks)]
        fit, check = i[::2], i[1::2]
        g = find_test(x[fit], y[fit] - p[fit], width, seed * 1000 + t)
        seen += 2 * len(fit)
        r = y[check] - p[check]
        candidates = {"auditor": apply_test(g, x[check]), "self": 1 - 2 * p[check]}
        corr = {k: float((d * r).mean()) for k, d in candidates.items()}
        kind = max(corr, key=lambda k: abs(corr[k]))
        if abs(corr[kind]) <= eps:
            passed = True
            break
        step = eps * float(np.sign(corr[kind]))
        model = g if kind == "auditor" else None
        steps.append((model, step))
        d_all = apply_test(model, x) if model is not None else 1 - 2 * p
        d_val = apply_test(model, xv) if model is not None else 1 - 2 * pv
        p, pv = (p + step * d_all).clamp(0, 1), (pv + step * d_val).clamp(0, 1)
        history.append({"seconds": time.perf_counter() - start, "val_log_loss": log_loss(pv.numpy(), val.y),
                        "audit_violation": abs(corr[kind]), "test": kind})
    seconds = time.perf_counter() - start

    @torch.no_grad()
    def predict(z):
        z = torch.from_numpy(z)
        q = torch.zeros(len(z))
        for model, step in steps:
            d = apply_test(model, z) if model is not None else 1 - 2 * q
            q = (q + step * d).clamp(0, 1)
        return q.numpy()

    info = {"train_seconds": seconds, "iterations": len(steps), "examples_trained": seen, "passed_audit": passed,
            "parameters": sum(w.numel() for m, _ in steps if m is not None for w in m.parameters())}
    return predict, info, history
