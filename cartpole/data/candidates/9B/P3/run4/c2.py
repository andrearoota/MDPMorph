import numpy as np

NAME = "action_consistency_for_nearby_states"


def transform(s0, rng):
    # Create a follow-up state with small perturbation in cart position
    eps = 0.01
    s0_prime = s0.copy()
    s0_prime[0] += eps
    return s0_prime


def score(src, fu):
    # Check action consistency for nearby initial states
    # For a correctly trained deterministic policy, actions should match
    # at least for the first 10 steps before noise causes divergence
    
    min_len = min(len(src.actions), len(fu.actions))
    if min_len == 0:
        return float('inf')
    
    # Check only the first 10 steps where states should still be similar
    window_size = min(10, min_len)
    matching_steps = sum(1 for t in range(window_size) if src.actions[t] == fu.actions[t])
    
    similarity = matching_steps / window_size
    
    # For correct agent, actions should match at least 95% of initial steps
    return max(0.0, 1.0 - similarity)
