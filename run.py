"""Compare ERM and OI training: python run.py --data synthetic|acs"""
import argparse, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from oi import data as D
from oi.erm import train_erm
from oi.learn import train_oi
from oi.metrics import evaluate

CONFIGS = {
    "erm_small": ("erm", dict(width=16)),
    "erm": ("erm", dict(width=64)),
    "oi": ("oi", dict()),
    # experiment 1: auditor class
    "oi_linear_auditor": ("oi", dict(width=0)),
    "oi_wide_auditor": ("oi", dict(width=64)),
    # experiment 2: tolerance epsilon
    "oi_eps0.05": ("oi", dict(eps=0.05)),
    "oi_eps0.01": ("oi", dict(eps=0.01)),
    # experiment 3: fresh data per round
    "oi_fresh": ("oi", dict(fresh=True)),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "acs"], default="synthetic")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=20000, help="training rows")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = f"results/{a.data}"
    os.makedirs(out, exist_ok=True)
    sizes = {"train": a.n, "val": 4000, "test": 20000}
    full = (D.synthetic if a.data == "synthetic" else D.acs)(sum(sizes.values()), seed=0)
    rows, curves = [], []
    for seed in range(a.seeds):
        s = D.standardize(D.split(full, sizes, seed))
        for name, (kind, kw) in CONFIGS.items():
            train = train_erm if kind == "erm" else train_oi
            predict, info, history = train(s["train"], s["val"], seed=seed, **kw)
            t = time.perf_counter()
            p = predict(s["test"].x)
            ms = 1000 * (time.perf_counter() - t)
            rows.append({"method": name, "seed": seed, **evaluate(p, s["test"]), **info, "predict_ms": ms})
            curves += [{"method": name, "seed": seed, "step": i, **h} for i, h in enumerate(history)]
            print(f"seed {seed} {name}: {info['train_seconds']:.1f}s", flush=True)
    rows, curves = pd.DataFrame(rows), pd.DataFrame(curves)
    rows.to_csv(f"{out}/results.csv", index=False)
    curves.to_csv(f"{out}/curves.csv", index=False)
    summary = rows.drop(columns="seed").groupby("method", sort=False).mean(numeric_only=True)
    summary.to_csv(f"{out}/summary.csv")
    print(summary.T.to_string(float_format=lambda v: f"{v:.4f}"))

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, d in curves[curves.seed == 0].groupby("method", sort=False):
        ax.plot(d.seconds, d.val_log_loss, label=name)
    ax.set(xscale="log", xlabel="training seconds", ylabel="validation log loss", ylim=(0.4, 0.8))
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/loss_vs_time.png", dpi=150)

if __name__ == "__main__":
    main()
