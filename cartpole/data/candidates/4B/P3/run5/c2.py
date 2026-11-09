import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored configuration.
    # This transformation relies on the physical symmetry of CartPole: if s requires action a, -s should require 1-a.
    return -s0


def score(src, fu):
    # Check if the actions at step 0 sum to 1 (opposite actions).
    # This is robust against noise since it only depends on initial states.
    return float(abs(src.actions[0] + fu.actions[0] - 1))
