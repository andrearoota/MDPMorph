import numpy as np

NAME = "Initial state symmetry check"


def transform(s0, rng):
    return -s0.copy()


def score(src, fu):
    # Actions should be complementary (sum to 1) for symmetric states
    expected_sum = 1.0
    actual_sum = float(src.actions[0]) + float(fu.actions[0])
    return abs(actual_sum - expected_sum)
