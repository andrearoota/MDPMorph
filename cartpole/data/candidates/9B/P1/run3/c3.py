import numpy as np

NAME = "cartpole_symmetry"


def transform(s0, rng):
    return -s0.copy()


def score(src, fu):
    # For each time step, check if actions are exactly opposite
    # src and fu have same length due to symmetric state transformation
    diff = (src.actions + fu.actions).reshape(-1)
    # If perfectly symmetric: src.action + fu.action should equal 1 at each step
    # So (src + fu) - 1 should be all zeros for correct behavior
    violations = np.abs(diff - 1.0)
    return float(np.mean(violations))
