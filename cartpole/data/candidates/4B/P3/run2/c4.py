import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Negate all components of the initial state to create a symmetric test case.
    # Since the environment dynamics are symmetric under this transformation,
    # a correctly trained agent should respond by inverting its action choices.
    return -s0.copy()


def score(src, fu):
    # Compare actions in both traces up to the common length.
    # A correct agent should choose action '1-a' for a mirrored state 'a'.
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    for t in range(min_len):
        if src.actions[t] + fu.actions[t] != 1:
            violations += 1
    return float(violations)
