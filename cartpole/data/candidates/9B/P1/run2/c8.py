import numpy as np

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    # Negate all state components to create a symmetric test case.
    # Physics is symmetric under this transformation for CartPole.
    return -s0.copy()


def score(src, fu):
    # Count action mismatches between source and transformed episodes.
    # For a correctly trained deterministic agent, these should be identical.
    # Each mismatch indicates potential corruption or asymmetry in the agent.
    return float(np.sum(src.actions != fu.actions))
