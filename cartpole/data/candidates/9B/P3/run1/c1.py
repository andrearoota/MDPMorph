import numpy as np
import math

NAME = "cartpole_symmetry"


def transform(s0, rng):
    """Create a mirrored state by negating cart position and pole angle."""
    return np.array([-s0[0], s0[1], -s0[2], s0[3]])


def score(src, fu):
    """Check that first actions are opposite for symmetric states."""
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return float('inf')
    
    # For symmetric states, actions should be flipped (0↔1)
    action_diff = abs(src.actions[0] - fu.actions[0])
    return 1.0 if action_diff != 1 else 0.0
