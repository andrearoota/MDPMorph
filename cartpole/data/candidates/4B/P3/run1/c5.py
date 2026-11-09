import numpy as np

NAME = "Symmetric Initial Action"


def transform(s0, rng):
    return -s0.copy()


def score(src, fu):
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return float(abs(a_src + a_fu - 1))
