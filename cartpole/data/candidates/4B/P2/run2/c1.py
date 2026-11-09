import numpy as np

NAME = "Symmetry Action Relation"


def transform(s0, rng):
    # Negate all components of the state to create a spatially mirrored initial state.
    # The environment physics are symmetric under this transformation.
    return -s0.copy()


def score(src, fu):
    # Check if the actions at step 0 are symmetric (summing to 1).
    # In a mirrored environment, pushing 'Left' should become 'Right'.
    # Correct agent: src_a + fu_a == 1.
    # Violation measure: deviation from 1.
    return abs(src.actions[0] + fu.actions[0] - 1)
