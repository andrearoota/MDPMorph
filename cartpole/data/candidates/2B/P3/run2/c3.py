import numpy as np

NAME = "trajectory_consistency"


def transform(s0, rng):
    s0_prime = s0.copy().astype(np.float64)
    for i in range(len(s0_prime)):
        # Use the provided rng to generate a small perturbation
        noise = rng.uniform(0, 1) * 1e-3
        s0_prime[i] += noise
    return s0_prime


def score(src, fu):
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Align actions based on episode length
    max_len = min(len(src_actions), len(fu_actions))
    
    # Check if actions are consistent (within a tolerance)
    match_count = 0
    for i in range(max_len):
        src_act = src_actions[i]
        fu_act = fu_actions[i]
        
        # For CartPole, actions are 0 or 1. We check exact match within tolerance
        if src_act == fu_act:
            match_count += 1
    
    # The relation holds if actions are consistent with the initial state perturbation.
    # A correct agent generalizes well, so actions should be similar.
    # If score is high (close to 1), it means actions are different -> violation.
    return float(1 - match_count / max_len)
