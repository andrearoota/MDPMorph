import numpy as np
import math

NAME = "action_consistency_symmetry"


def transform(s0, rng):
    """Apply symmetric transformation to cart position."""
    s_new = s0.copy()
    # Flip sign of cart position with 50% probability
    if rng.random() < 0.5:
        s_new[0] = -s0[0]
    return s_new


def score(src, fu):
    """Score the relation violation based on action consistency."""
    # Get number of steps taken in each episode
    len_src = src.length
    len_fu = fu.length
    
    # If episodes have different lengths, this is a major violation
    if len_src != len_fu:
        return abs(len_src - len_fu)
    
    # Compare actions at corresponding time steps
    max_actions_diff = 0.0
    
    # Check first min(len_src, len_fu) steps
    common_len = min(len_src, len_fu)
    for t in range(common_len):
        if src.actions[t] != fu.actions[t]:
            max_actions_diff += 1.0
    
    # If one episode is longer, check the extra steps too
    if len_src > len_fu:
        for t in range(len_fu, len_src):
            if src.actions[t] != 0 and src.actions[t] == 1:
                max_actions_diff += 1.0
    elif len_fu > len_src:
        for t in range(len_src, len_fu):
            if fu.actions[t] != 0 and fu.actions[t] == 1:
                max_actions_diff += 1.0
    
    # Normalize by total steps to get violation metric
    total_steps = common_len + (len_src > len_fu) * (len_src - len_fu) + (len_fu > len_src) * (len_fu - len_src)
    if total_steps == 0:
        return 0.0
    
    # Score is the fraction of different actions
    score = max_actions_diff / float(total_steps)
    
    return score
