import numpy as np

NAME = "State Reflection Action Symmetry"


def transform(s0, rng):
    # Negate all state variables to create a mirrored initial state.
    return -s0.copy()


def score(src, fu):
    actions_src = src.actions
    actions_fu = fu.actions
    
    # Compare actions up to the length of the shorter episode
    min_len = min(len(actions_src), len(actions_fu))
    violations = 0
    for i in range(min_len):
        # In a mirrored state, action 0 (left) should become 1 (right) and vice versa.
        if actions_src[i] + actions_fu[i] != 1:
            violations += 1
    return float(violations)
