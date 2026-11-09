import numpy as np

NAME = "symmetry_action_flip"


def transform(s0, rng):
    # Negate cart position and pole angle (indices 0 and 2)
    # Keep velocities unchanged (indices 1 and 3)
    s0_transformed = s0.copy()
    s0_transformed[0] = -s0_transformed[0]
    s0_transformed[2] = -s0_transformed[2]
    return s0_transformed


def score(src, fu):
    # Count action mismatches under symmetry transformation
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    
    for i in range(min_len):
        expected_action = 1 - src.actions[i]
        if fu.actions[i] != expected_action:
            violations += 1
    
    return float(violations)
