import numpy as np

NAME = "policy_stability_under_small_perturbation"


def transform(s0, rng):
    # Add tiny perturbation to test policy stability under small state changes
    delta = 1e-6
    return s0 + delta * rng.normal(size=(4,), loc=0, scale=1)


def score(src, fu):
    # Count action differences in early steps before environment noise diverges states
    # For a deterministic policy with stable decision boundaries, these should match
    max_steps = min(5, min(len(src.actions), len(fu.actions)))
    diff_count = np.sum(src.actions[:max_steps] != fu.actions[:max_steps])
    return float(diff_count)
