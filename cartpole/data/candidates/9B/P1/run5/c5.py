import numpy as np
import math

NAME = "state_sign_flip_action_opposite"


def transform(s0, rng):
    """Flip signs of cart position and pole angle to create symmetric state."""
    s1 = np.zeros(4)
    # Flip cart position (index 0) and pole angle (index 2)
    s1[0] = -s0[0]
    s1[1] = s0[1]  # Keep velocity sign as-is for symmetry
    s1[2] = -s0[2]
    s1[3] = -s0[3]  # Flip angular velocity sign for consistency
    return s1


def score(src, fu):
    """Measure violation of action symmetry under state sign flip."""
    if src is None or fu is None:
        return 0.0
    
    # Check if actions are opposite when states have flipped signs
    if src.length == 0 or fu.length == 0:
        return 0.0
    
    # Compare first action of each episode
    if len(src.actions) > 0 and len(fu.actions) > 0:
        a_src = src.actions[0]
        a_fu = fu.actions[0]
        
        # For symmetric states, actions should be opposite (0 vs 1 or 1 vs 0)
        expected_opposite = abs(a_src - a_fu) == 1.0
        
        # Return violation score: larger when relation is violated
        return float(not expected_opposite) * 1.0 + src.length / 500.0
    else:
        return 0.0
