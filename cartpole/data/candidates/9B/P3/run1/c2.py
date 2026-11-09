import numpy as np

NAME = "action_consistency_under_tiny_perturbation"


def transform(s0, rng):
    # Add tiny numerical perturbation to test policy stability
    eps = 1e-8
    return s0 + rng.uniform(-eps, eps, size=s0.shape)


def score(src, fu):
    # Check if first action differs between source and follow-up episodes
    # Returns 1.0 if actions differ (violation), 0.0 otherwise
    return float(src.actions[0] != fu.actions[0])
