import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Invert all physical state variables to create a mirrored initial state
    return np.array([-s0[0], -s0[1], -s0[2], -s0[3]])


def score(src, fu):
    # Count steps where the action in the follow-up episode is not the bitwise inverse of the source
    mismatches = 0
    min_len = min(len(src.actions), len(fu.actions))
    for i in range(min_len):
        if src.actions[i] + fu.actions[i] != 1:
            mismatches += 1
    return float(mismatches)
