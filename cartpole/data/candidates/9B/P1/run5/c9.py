import numpy as np

NAME = "perturbation_length_consistency"


def transform(s0, rng):
    # Add small perturbation to all observations while preserving decision context
    delta = 0.01
    return s0 + delta


def score(src, fu):
    # Measure episode length difference between source and follow-up executions
    return abs(src.length - fu.length)
