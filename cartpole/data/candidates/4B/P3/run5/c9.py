import numpy as np

NAME = "SymmetricFirstAction"


def transform(s0, rng):
    # Transform the initial state by negating all components to create a mirrored state.
    # This creates a physically symmetric state (x -> -x, theta -> -theta) relative to the original.
    return -s0


def score(src, fu):
    # If states are identical (e.g., s0 approx 0), the symmetry relation is undefined or vacuous.
    if np.allclose(src.states[0], fu.states[0]):
        return 0.0
    
    # Check if the first actions sum to 1. For a correct agent, pi(s) + pi(-s) = 1.
    # Actions are 0 or 1, so sum is 0, 1, or 2.
    diff = abs(src.actions[0] + fu.actions[0] - 1)
    return float(diff)
