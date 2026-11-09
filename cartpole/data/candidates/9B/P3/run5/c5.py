import numpy as np

NAME = "symmetry_policy"


def transform(s0, rng):
    # Mirror all state variables (flip signs) to test policy symmetry
    return -s0.copy()


def score(src, fu):
    # Check that actions are opposite at each overlapping step
    # For a correctly trained symmetric policy: π(s) + π(-s) == 1
    max_steps = min(len(src.actions), len(fu.actions))
    violations = sum(1 for i in range(max_steps) 
                     if src.actions[i] + fu.actions[i] != 1)
    return float(violations)
