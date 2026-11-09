import numpy as np
import math

NAME = "cartpole_symmetry"

def transform(s0, rng):
    """
    Transform the initial state by negating all components.
    This exploits the symmetry of CartPole physics under full state reflection:
    (x, v_x, theta, omega) -> (-x, -v_x, -theta, -omega).
    The correct agent must choose the flipped action for this mirrored state.
    """
    return -s0.copy()

def score(src, fu):
    """
    Score the consistency of actions between source and follow-up episodes.
    If states are negated (or zero), actions should be flipped (sum to 1).
    If states are identical (zero state), actions should be equal.
    Returns 0.0 for valid, >0.0 for violation.
    """
    s_src = src.states[0]
    s_fu = fu.states[0]
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # Check if states are related by negation (handles zero state case)
    # Negation is exact for floats, so we check equality or near-zero.
    is_negated = np.allclose(s_src, -s_fu)
    
    if not is_negated:
        # Should not happen with correct transform, but treat as violation to be safe
        return 1.0
    
    # Determine expected action relationship based on whether state is zero
    # (Zero state case: s_src == s_fu, expect actions equal)
    # (Negated case: s_src != s_fu, expect actions flipped)
    if np.allclose(s_src, 0.0):
        return 1.0 if a_src != a_fu else 0.0
    else:
        return 1.0 if (a_src + a_fu) != 1 else 0.0
