import numpy as np

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    # Returns the mirrored state -s0. 
    # This exploits the physical symmetry of CartPole where negating all states implies
    # an inverted force direction should be optimal (Left becomes Right).
    return -s0.copy()


def score(src, fu):
    # Check if the initial action is consistent with state symmetry (inverted).
    # If src.action == 0, we expect fu.action == 1.
    # If they match (both 0 or both 1), the symmetry is violated.
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 1.0
    
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    
    # Correct relation: a_src + a_fu == 1 (e.g., 0 and 1)
    if a_src + a_fu == 1:
        return 0.0
    else:
        return 1.0
