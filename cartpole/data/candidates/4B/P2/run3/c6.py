import numpy as np

NAME = "State Action Symmetry"


def transform(s0, rng):
    # Transform the state by negating all components (x, v, theta, omega).
    # This creates a symmetric follow-up test case based on the environment's spatial symmetry.
    return -s0.copy()


def score(src, fu):
    # Check if the action taken on s0 and the action taken on -s0 are complementary (sum to 1).
    # A correctly trained agent should satisfy: pi(s) = 1 - pi(-s).
    # We use the first action (t=0) to avoid noise-induced divergence in later steps.
    try:
        a_src = float(src.actions[0])
        a_fu = float(fu.actions[0])
        return abs(a_src + a_fu - 1.0)
    except IndexError:
        # If actions are empty, the episode ended immediately.
        return float('inf')
