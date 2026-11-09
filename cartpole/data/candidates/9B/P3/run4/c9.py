import numpy as np

NAME = "cartpole_symmetric_action_consistency"


def transform(s0, rng):
    """Flip signs of cart position (index 0) and pole angle (index 2)."""
    s0_flip = s0.copy()
    s0_flip[0] = -s0_flip[0]  # cart position
    s0_flip[2] = -s0_flip[2]  # pole angle
    return s0_flip


def score(src, fu):
    """Compare action sequences between source and flipped-state episodes.
    
    For a correctly trained deterministic agent, the actions should be identical
    when states are symmetrically related (same magnitude but opposite sign).
    This detects faults in network weights that break expected symmetry behavior.
    """
    # Actions should match for symmetric states under correct policy
    src_actions = src.actions.copy()
    fu_actions = fu.actions.copy()
    
    # Compare action sequences element-wise
    diff_count = np.sum(src_actions != fu_actions)
    
    # Also check if episode lengths differ (should be similar for symmetric states)
    length_diff = abs(src.length - fu.length)
    
    # Combined violation score
    return float(diff_count + length_diff / 2.0)
