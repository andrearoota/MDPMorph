import numpy as np

NAME = "cartpole_left_right_symmetry"


def transform(s0, rng):
    """Negate all state components to create a mirrored test case."""
    return np.array([-s0[0], -s0[1], -s0[2], -s0[3]], dtype=np.float64)


def score(src, fu):
    """Check if the agent's action flips correctly in mirrored states."""
    # For a well-trained symmetric policy: π(-s) = 1 - π(s)
    expected_action = 1.0 - float(src.actions[0])
    actual_action = float(fu.actions[0])
    
    # Return violation magnitude (0 if perfectly symmetric)
    return abs(actual_action - expected_action)
