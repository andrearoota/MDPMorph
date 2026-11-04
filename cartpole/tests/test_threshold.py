import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from threshold import train_tau  # noqa: E402


def test_no_training_violation_any_scale():
    rng = np.random.default_rng(0)
    for scale in (1e-3, 1.0, 1e4):
        scores = rng.lognormal(0, 1, 3000) * scale
        out = train_tau(scores, lr=0.1)
        assert out["converged"] and np.sum(scores > out["tau"]) == 0
        # tau ends just above the largest score: within one up-step
        assert out["tau"] - scores.max() <= 0.1 * out["sigma"] + 1e-12


def test_constant_negative_scores_tighten_towards_them():
    scores = np.full(3000, -60.0)
    out = train_tau(scores, lr=0.01)
    assert -60.0 <= out["tau"] < 0.0
