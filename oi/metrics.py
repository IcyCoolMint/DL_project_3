import numpy as np

def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def ece(p, y, n_bins=10):
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(np.sum((y - p)[bins == b])) for b in range(n_bins)) / len(y))

def evaluate(p, data):
    out = {"log_loss": log_loss(p, data.y), "brier": float(np.mean((p - data.y) ** 2)),
           "accuracy": float(np.mean((p > 0.5) == data.y)), "ece": ece(p, data.y)}
    groups = [ece(p[m], data.y[m]) for m in data.groups.values() if m.sum() >= 100]
    out["worst_group_ece"] = max(groups) if groups else float("nan")
    if data.p_star is not None:
        out["l1_to_pstar"] = float(np.mean(np.abs(p - data.p_star)))
    return out
