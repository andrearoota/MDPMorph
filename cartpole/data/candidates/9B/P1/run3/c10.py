import numpy as np

NAME = "nearby_state_action_smoothness"


def transform(s0, rng):
    """Add small perturbation to initial state within valid bounds."""
    eps = 0.01
    s1 = s0 + rng.uniform(-eps, eps, size=4)
    return np.clip(s1, -4.8, 4.8)


def score(src, fu):
    """Measure action sequence difference for overlapping steps."""
    min_len = min(len(src.actions), len(fu.actions))
    if min_len == 0:
        return 0.0
    action_diff = np.sum(np.abs(src.actions[:min_len] - fu.actions[:min_len])) / min_len
    return float(action_diff)
