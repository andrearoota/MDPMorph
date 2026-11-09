import numpy as np

NAME = "left_right_action_symmetry"


def transform(s0, rng):
    # Negate cart position and pole angle for left-right mirror symmetry
    return np.array([-s0[0], s0[1], -s0[2], s0[3]])


def score(src, fu):
    # For mirrored initial states, first actions should be opposite
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 0.0
    
    expected_fu_action = 1 - src.actions[0]
    violation = float(0.0 if fu.actions[0] == expected_fu_action else 1.0)
    
    return violation
