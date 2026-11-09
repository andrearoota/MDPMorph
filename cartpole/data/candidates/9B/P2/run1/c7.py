import numpy as np

NAME = "sign_flip_symmetry"

def transform(s0, rng):
    return -s0.copy()

def score(src, fu):
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 0.0
    violation = abs((src.actions[0] + fu.actions[0]) - 1.0)
    return violation
