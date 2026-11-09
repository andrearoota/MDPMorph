import numpy as np

NAME = "Input Perturbation Action Consistency"


def transform(s0, rng):
    # Add small Gaussian noise to the initial state to create a follow-up test case
    eps = 0.01
    noise = rng.normal(0, eps, size=4)
    return s0 + noise


def score(src, fu):
    # The relation holds if the first action is identical for both episodes.
    # A corrupted agent may produce different actions for slightly different states.
    return 1.0 if src.actions[0] != fu.actions[0] else 0.0
