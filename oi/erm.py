"""Traditional pipeline: minimise cross-entropy by gradient descent, early stopping on validation."""
import copy, time
import numpy as np
import torch
from torch import nn

def net(d, width, depth=2):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 1))

def train_erm(train, val, seed=0, width=64, max_epochs=100, patience=8, lr=3e-3):
    torch.manual_seed(seed)
    start = time.perf_counter()
    x, y = torch.from_numpy(train.x), torch.from_numpy(train.y)
    xv, yv = torch.from_numpy(val.x), torch.from_numpy(val.y)
    model, loss_fn = net(x.shape[1], width), nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad, history, seen = float("inf"), None, 0, [], 0
    for epoch in range(max_epochs):
        for i in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss_fn(model(x[i]).squeeze(1), y[i]).backward()
            opt.step()
        seen += len(x)
        with torch.no_grad():
            v = loss_fn(model(xv).squeeze(1), yv).item()
        history.append({"seconds": time.perf_counter() - start, "val_log_loss": v})
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    seconds = time.perf_counter() - start

    @torch.no_grad()
    def predict(z):
        return torch.sigmoid(model(torch.from_numpy(z)).squeeze(1)).numpy()

    info = {"train_seconds": seconds, "iterations": len(history), "examples_trained": seen,
            "parameters": sum(p.numel() for p in model.parameters())}
    return predict, info, history
