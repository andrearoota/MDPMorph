import numpy as np

NAME = "Symmetric State Action Flip"


def transform(s0, rng):
    # Invert all state variables: x->-x, v->-v, theta->-theta, w->-w.
    # This produces a physically symmetric initial state relative to the origin.
    return -s0


def score(src, fu):
    # Count actions where the relation is violated.
    # Relation: action(fu) should be 1 - action(src) for each step.
    length = min(len(src.actions), len(fu.actions))
    violations = 0
    for i in range(length):
        expected_action = 1 - src.actions[i]
        if fu.actions[i] != expected_action:
            violations += 1
    return float(violations)
