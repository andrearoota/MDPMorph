import numpy as np

NAME = "symmetry_inversion"


def transform(s0, rng):
    # Negate all components of the state to exploit physical symmetry.
    # The agent should flip its action (0 <-> 1) when the environment is mirrored around zero.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions sum to 1, indicating perfect symmetry inversion.
    # A correct agent satisfies: action(s) + action(-s) == 1.
    # Corrupted agents (random weights) will likely fail this check.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    violation = abs(a_src + a_fu - 1.0)
    return float(violation)
