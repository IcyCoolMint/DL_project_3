"""Datasets. Each returns features, labels, named groups and (synthetic only) p*."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    groups: dict      # name -> boolean mask
    seen: list        # group names the fixed-list auditor may use
    heldout: list     # group names it never sees
    p_star: np.ndarray = None

    def take(self, idx):
        return Data(self.x[idx], self.y[idx], {k: v[idx] for k, v in self.groups.items()},
                    self.seen, self.heldout, None if self.p_star is None else self.p_star[idx])

def synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 6))
    a, b, c, d = (rng.random((4, n)) < np.array([[0.3], [0.5], [0.15], [0.25]]))
    logit = (1.2 * z[:, 0] - z[:, 1] + 0.8 * z[:, 2] * z[:, 3]
             + 1.0 * a - 1.8 * (a & b) - 2.0 * c * z[:, 0] + 1.2 * d * np.sin(2 * z[:, 4]))
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(np.float32)
    x = np.column_stack([z, a, b, c, d]).astype(np.float32)
    groups = {"a": a, "b": b, "c": c, "d": d, "a&b": a & b, "c&d": c & d}
    return Data(x, y, groups, ["a", "b", "c"], ["d", "a&b", "c&d"], p)

def build_acs(feats, y, names):
    """Turn a raw ACSIncome feature matrix into a Data object."""
    col = {k: np.nan_to_num(feats[:, i]) for i, k in enumerate(names)}
    numeric = ["AGEP", "SCHL", "WKHP"]
    parts = [col[k][:, None] for k in numeric]
    for k in names:
        if k not in numeric:
            _, inv = np.unique(col[k], return_inverse=True)
            parts.append(np.eye(inv.max() + 1, dtype=np.float32)[inv])
    x = np.hstack(parts).astype(np.float32)
    female, older = col["SEX"] == 2, col["AGEP"] >= 50
    race = {f"race{r}": col["RAC1P"] == r for r in (1, 2, 6)}  # White, Black, Asian
    groups = {"female": female, "male": ~female, **race, "age50+": older}
    for r, m in race.items():
        groups[f"female&{r}"] = female & m
    seen = ["female", "male", *race]
    heldout = [g for g in groups if g not in seen]
    return Data(x, np.asarray(y, np.float32).ravel(), groups, seen, heldout)

def acs(n, seed=0, state="CA", year="2018"):
    from folktables import ACSDataSource, ACSIncome
    source = ACSDataSource(survey_year=year, horizon="1-Year", survey="person")
    frame = source.get_data(states=[state], download=True)
    feats, y, _ = ACSIncome.df_to_numpy(frame)
    idx = np.random.default_rng(seed).permutation(len(y))[:n]
    return build_acs(feats[idx], y[idx], ACSIncome.features)

def split(data, sizes, seed):
    """sizes: dict name -> count. Splits are disjoint."""
    need = sum(sizes.values())
    if need > len(data.y):
        raise ValueError(f"need {need} rows, have {len(data.y)}")
    idx, out, start = np.random.default_rng(seed).permutation(len(data.y)), {}, 0
    for name, k in sizes.items():
        out[name] = data.take(idx[start:start + k])
        start += k
    return out

def standardize(splits, ref="train"):
    mu, sd = splits[ref].x.mean(0), splits[ref].x.std(0)
    sd[sd < 1e-6] = 1
    for s in splits.values():
        s.x = ((s.x - mu) / sd).astype(np.float32)
    return splits
