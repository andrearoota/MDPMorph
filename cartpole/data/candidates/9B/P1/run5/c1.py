import numpy as np

NAME = "symmetry"


def transform(s0, rng):
    """
    Transforms the initial state by negating all components to exploit environment symmetry.
    A correctly trained agent should behave symmetrically: action(-s) = 1 - action(s).
    """
    # Negate all dimensions of the state vector. 
    # We use .copy() to ensure we return a new array and do not mutate s0.
    return -s0.copy()


def score(src, fu):
    """
    Computes the violation metric based on action inversion and episode length equality.
    For a symmetric policy: src.action[t] should equal 1 - fu.action[t].
    Also, due to symmetric dynamics, src.length should equal fu.length.
    Returns a float where larger values indicate more violation.
    """
    try:
        src_len = int(src.length)
        fu_len = int(fu.length)
    except (AttributeError, TypeError):
        return float('inf')

    # Length difference contributes to violation score
    length_diff = abs(src_len - fu_len)
    
    # Compare actions up to the minimum episode length
    min_len = min(src_len, fu_len)
    
    src_actions = src.actions[:min_len]
    fu_actions = fu.actions[:min_len]
    
    # Calculate inversion error: expected action is 1 - fu_action
    # Since actions are 0 or 1 (or close to it), the difference should be near 0.
    inv_fu_actions = 1.0 - fu_actions
    action_diff = np.sum(np.abs(src_actions - inv_fu_actions))
    
    return length_diff + float(action_diff)
