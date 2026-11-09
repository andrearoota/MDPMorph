import numpy as np

NAME = "Symmetric Action Inversion"


def transform(s0, rng):
    # Transform the initial state by negating all components.
    # This creates a mirrored physical situation.
    # For a correctly trained agent, this should result in the opposite action at step 0.
    return -s0


def score(src, fu):
    # Relation: Actions should be inverted under state inversion.
    # We check the first action (step 0) to avoid noise-induced divergence in subsequent states.
    # If src.actions[0] == fu.actions[0], symmetry is violated (score > tau).
    if src.actions[0] == fu.actions[0]:
        return 1.0
    else:
        return 0.0
