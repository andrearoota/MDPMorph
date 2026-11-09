import numpy as np

NAME = "Symmetric State Action Flip"


def transform(s0, rng):
    # Negate all components of the initial state to test for policy symmetry.
    return -s0.copy()


def score(src, fu):
    # Count steps where actions are not bitwise inverses (a_src + a_fu != 1).
    # We compare up to the length of the shorter episode to handle potential noise-induced termination differences.
    min_len = min(src.length, fu.length)
    mismatches = np.sum((src.actions[:min_len] + fu.actions[:min_len]) != 1)
    return float(mismatches)
