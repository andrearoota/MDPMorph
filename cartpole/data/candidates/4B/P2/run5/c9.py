import numpy as np

NAME = "SymmetricInitialAction"


def transform(s0, rng):
    # Transform s0 to its mirror image by negating all state components.
    # This corresponds to a horizontal reflection of the environment.
    # The agent's policy should choose the opposite action in the mirrored state.
    return -s0.copy()


def score(src, fu):
    # Check if the first action in source and follow-up episodes are opposites.
    # Actions are 0 (push left) or 1 (push right). In a mirrored state, 
    # the correct agent should choose 1 - a_0. Thus, sum of actions should be 1.
    # Score is 0 if satisfied, 1 if violated.
    return abs(src.actions[0] + fu.actions[0] - 1)
