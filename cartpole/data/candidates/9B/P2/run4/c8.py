import numpy as np

NAME = "spatial_symmetry_action_flip"


def transform(s0, rng):
    # Create spatial reflection by negating all state components
    return np.array([-s0[0], -s0[1], -s0[2], -s0[3]])


def score(src, fu):
    # Measure violation of action symmetry under state reflection
    # For a symmetric policy: action at reflected state = 1 - action at original state
    violations = 0
    min_len = min(len(src.actions), len(fu.actions))
    for i in range(min_len):
        expected_action = 1 - src.actions[i]
        if fu.actions[i] != expected_action:
            violations += 1
    return float(violations) / max(1, min_len)
