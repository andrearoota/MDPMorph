import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Create a symmetric initial state by negating all components (horizontal reflection).
    # This exploits the physical symmetry of the CartPole environment around the origin.
    return -s0.copy()


def score(src, fu):
    # For a correctly trained agent, actions for symmetric states should be opposite.
    # If src action is 0 (Left), fu action should be 1 (Right) and vice versa.
    # The sum of actions should be 1.
    return abs(src.actions[0] + fu.actions[0] - 1)
