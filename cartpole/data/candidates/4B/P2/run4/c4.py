import numpy as np

NAME = "Symmetry Action Inversion"


def transform(s0, rng):
    # Transform the initial state by negating all components.
    # This corresponds to a spatial reflection (left <-> right) in the CartPole environment.
    return -s0


def score(src, fu):
    # The relation: For a correctly trained agent, the action taken on the mirrored state
    # should be the inverse of the action taken on the original state.
    # i.e., if src pushes left (0), fu should push right (1), and vice versa.
    # Score is the deviation from this expected sum of 1.
    return float(abs(src.actions[0] + fu.actions[0] - 1))
