import numpy as np

NAME = "State Negation Symmetry"


def transform(s0, rng):
    # Returns the follow-up initial state by negating all components of s0.
    # This creates a symmetric counterpart in the environment where physics and 
    # termination conditions are invariant, but directions are flipped.
    return -s0.copy()


def score(src, fu):
    # Counts the number of time steps where the follow-up action is not the 
    # bitwise complement (1 - action) of the source action.
    violations = 0
    for a_src, a_fu in zip(src.actions, fu.actions):
        if a_src != (1 - a_fu):
            violations += 1
    return float(violations)
