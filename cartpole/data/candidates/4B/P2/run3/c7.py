import numpy as np

NAME = "SymmetryInvariance"


def transform(s0, rng):
    # Invert the initial state to test spatial symmetry of the policy.
    # A correct agent should push Left (0) in state s and Right (1) in state -s.
    return -s0.copy()


def score(src, fu):
    # Check if the action at step 0 is symmetric with respect to negated input.
    # If src starts at s and fu starts at -s, then a_symmetric(s) != a_symmetric(-s) should hold.
    # Specifically, for CartPole, pushing Left (0) in state s should correspond to 
    # pushing Right (1) in state -s.
    # Thus, src.actions[0] + fu.actions[0] == 1 should be true.
    # We return the magnitude of violation (0 if symmetric, 1 if not).
    return abs(src.actions[0] + fu.actions[0] - 1)
