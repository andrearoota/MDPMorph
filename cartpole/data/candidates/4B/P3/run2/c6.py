import numpy as np

NAME = "Symmetry Action Invariance"


def transform(s0, rng):
    # Negate the state vector to create a symmetric follow-up test case.
    # A correct agent should choose an action that opposes the initial lean.
    return -s0


def score(src, fu):
    # Check if the actions at step 0 are opposite (sum to 1).
    # src.actions[0] and fu.actions[0] correspond to actions taken on s0 and -s0.
    # For a correct agent, these actions should sum to 1 (e.g., 0 and 1).
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    
    return float(1.0 if a_src + a_fu != 1 else 0.0)
