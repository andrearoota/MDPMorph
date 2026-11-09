import numpy as np

NAME = "state_sign_flip_symmetry"


def transform(s0, rng):
    # Negate all observation values to create a symmetric state
    return -s0


def score(src, fu):
    # Count action mismatches between source and follow-up episodes
    # In symmetric states, actions should be flipped (0→1, 1→0)
    src_len = min(len(src.actions), len(fu.actions))
    violations = sum(1 for i in range(src_len) 
                     if src.actions[i] != 1 - fu.actions[i])
    return float(violations)
