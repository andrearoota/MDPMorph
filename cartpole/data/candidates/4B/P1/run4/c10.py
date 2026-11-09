import numpy as np

NAME = "Symmetry Action Complementarity"


def transform(s0, rng):
    # Create a follow-up state that is the exact mirror of the source state
    # by negating all position and angle components. The environment physics 
    # are symmetric under this transformation combined with action swapping.
    return -s0.copy()


def score(src, fu):
    # A trained agent should respect the symmetry of the environment.
    # If it pushes Left (0) in the source state, it should push Right (1) 
    # in the mirrored follow-up state at the same time step.
    min_len = min(src.length, fu.length)
    mismatches = 0
    for t in range(min_len):
        if src.actions[t] + fu.actions[t] != 1:
            mismatches += 1
    return float(mismatches)
