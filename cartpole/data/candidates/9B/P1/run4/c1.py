import numpy as np

NAME = "SymmetryActionFlip"


def transform(s0, rng):
    # Invert all state coordinates to simulate a mirrored environment.
    # The agent should choose the opposite action for the inverted state.
    return -s0.copy()


def score(src, fu):
    violations = 0.0
    min_len = min(src.length, fu.length)
    for t in range(min_len):
        # For a correct agent, actions must be inverse (sum to 1).
        # If they are equal (both 0 or both 1), it's a violation.
        if src.actions[t] == fu.actions[t]:
            violations += 1.0
    return violations
