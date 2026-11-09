import numpy as np

NAME = "sign_flip_symmetry"

def transform(s0, rng):
    return -s0.copy()

def score(src, fu):
    # Check action symmetry and episode length equality under state sign flip
    
    # Length difference (should be 0 for symmetric dynamics)
    length_diff = abs(src.length - fu.length)
    
    # Action mismatch count up to min length
    min_len = min(src.length, fu.length)
    src_actions = src.actions[:min_len]
    fu_actions = fu.actions[:min_len]
    
    # For correct agent: each action pair should sum to 1 (opposite actions)
    action_mismatch = np.sum(np.abs((src_actions + fu_actions) - 1.0))
    
    return float(length_diff + action_mismatch)
