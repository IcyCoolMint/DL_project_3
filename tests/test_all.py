import numpy as np
from oi import data as D
from oi.learn import train_oi

def test_oi_learns_from_zero():
    s = D.standardize(D.split(D.synthetic(5000), {"train": 3000, "val": 1000, "test": 1000}, 0))
    predict, info, _ = train_oi(s["train"], s["val"], eps=0.05)
    p, y = predict(s["test"].x), s["test"].y
    assert info["iterations"] > 0 and p.min() >= 0 and p.max() <= 1
    assert np.mean((p - y) ** 2) < np.mean((y.mean() - y) ** 2)

def test_pass_means_no_update():
    s = D.split(D.synthetic(2000), {"train": 1500, "val": 500}, 0)
    predict, info, _ = train_oi(s["train"], s["val"], eps=2.0)
    assert info["passed_audit"] and not predict(s["val"].x).any()
