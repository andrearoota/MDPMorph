import numpy as np

NAME = "Symmetric State Action Inversion"


def transform(s0, rng):
    # Transform the source state by negating all observations.
    # This creates a mirrored physical state (e.g., pole leaning left vs right).
    # A trained agent should take the inverse action to balance the pole.
    return -s0.copy()


def score(src, fu):
    # The relation is that for an inverted state s', the optimal action a' should be 1 - a.
    # We check if the sum of actions at step 0 is 1 (inverse binary).
    # src.actions[0] and fu.actions[0] are expected to be 0 or 1.
    # A correct agent will have a_src + a_fu = 1.
    return float(abs(src.actions[0] + fu.actions[0] - 1))
