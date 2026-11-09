import numpy as np

NAME = "symmetric_initial_action_consistency"


def transform(s0, rng):
    """Negate all state components to create a symmetric test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of symmetry: actions should be opposite for negated states."""
    # For a correct policy respecting environment symmetry:
    # π(s) = a implies π(-s) = 1 - a
    # Check if this holds at the initial step
    action_sum = src.actions[0] + fu.actions[0]
    return float(abs(action_sum - 1.0))
