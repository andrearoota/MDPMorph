import numpy as np

NAME = "CartPole Action Symmetry"


def transform(s0, rng):
    """
    Negates all components of the initial state to create a symmetric follow-up test case.
    s0' = -s0.
    The physics is symmetric such that applying force '1-a' to inverted state '-s' mirrors
    the dynamics of applying 'a' to 's'.
    """
    return -s0.copy()


def score(src, fu):
    """
    Counts the number of steps where the action symmetry is violated.
    For a correctly trained agent, actions in the follow-up episode should be 
    bitwise negations of the source episode (a + a' == 1).
    Due to independent noise in the environment, exact state mirroring is not guaranteed 
    for t > 0, but a correct agent should maintain symmetry better than a corrupted one.
    """
    mismatches = 0
    # Ensure we don't index out of bounds if lengths differ slightly (shouldn't happen)
    min_len = min(len(src.actions), len(fu.actions))
    
    for i in range(min_len):
        action_src = src.actions[i]
        action_fu = fu.actions[i]
        
        # Check symmetry: a + a' should be 1 (0+1 or 1+0)
        if action_src + action_fu != 1:
            mismatches += 1
            
    return float(mismatches)
