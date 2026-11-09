import numpy as np

NAME = "State Inversion Symmetry"


def transform(s0, rng):
    return -s0.copy()


def score(src, fu):
    common_len = min(len(src.actions), len(fu.actions))
    matches = sum(src.actions[:common_len] == fu.actions[:common_len])
    return float(matches)
