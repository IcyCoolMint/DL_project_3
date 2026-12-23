# Traditional training vs Outcome Indistinguishability

- **ERM:** minimise cross-entropy by gradient descent on an MLP (`oi/erm.py`).
- **OI:** start at p = 0; audit with tests, update p, stop when the audit passes (`oi/learn.py`).

## Run
    pip install -r requirements.txt
    python -m pytest -q
    python run.py                 # synthetic data with known p*
    python run.py --data acs      # ACS Income, CA 2018 (downloads via folktables)

## Note:
- An auditor is itself a small network fitted by gradient steps to maximise correlation with the
  residual. The predictor is never trained on a loss; it is a sum of clipped test updates.
- Lecture Proposition 1.2 needs tests for the predictor's own loss and for each h in H. Here the
  updates use squared-loss tests. Log loss is reported but not guaranteed by these tests.
- PASS means the search found no violating test, not that none exists.
- Timing is single-thread CPU and depends on implementation and tuning.
- `examples_trained` counts examples used in gradient steps.
