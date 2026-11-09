import numpy as np

NAME = "state_sign_symmetry"


def transform(s0, rng):
    """Negate all state values to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry under state sign negation.
    
    Returns 0 if actions are properly inverted (src acts = 1-a_fu) or equal for invalid states.
    Returns positive value proportional to deviation from expected symmetry.
    """
    # Check that actions are inverses when both episodes have similar lengths
    # and when the final states are comparable in magnitude
    
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Get first action pair for comparison
    if len(src_actions) > 0 and len(fu_actions) > 0:
        # For deterministic agent with sign symmetry, actions should be flipped
        # src.action + fu.action should equal 1 at each time step where both exist
        mismatch = np.sum(np.abs(src_actions + fu_actions - 1.0))
        return float(mismatch) / max(len(src_actions), len(fu_actions))
    
    # If either episode is empty (shouldn't happen normally), return 0
    return 0.0
