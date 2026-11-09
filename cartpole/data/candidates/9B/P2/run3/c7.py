import numpy as np

NAME = "cartpole_symmetry_action"


def transform(s0, rng):
    """Negate all observations to create a symmetric test case."""
    return -s0.copy()


def score(src, fu):
    """Check if actions are opposite under state negation. Returns 1 if violated, 0 otherwise."""
    # If the agent is deterministic and respects symmetry:
    # action on original state + action on negated state should equal 1 (opposite)
    action_sum = src.actions[0] + fu.actions[0]
    return float(abs(action_sum - 1.0))
