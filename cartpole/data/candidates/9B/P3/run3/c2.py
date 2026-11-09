import numpy as np

NAME = "small_perturbation_action_consistency"


def transform(s0, rng):
    # Add very small random perturbation to test state stability
    eps = 1e-6
    return s0 + rng.uniform(-eps, eps, size=(4,))


def score(src, fu):
    # Count how many consecutive actions differ at the start of both episodes
    # For a well-trained deterministic agent, small perturbations should not change
    # the policy's decisions for early steps (should match until trajectories diverge)
    
    min_len = min(len(src.actions), len(fu.actions))
    if min_len == 0:
        return 0.0
    
    # Compare actions step by step, starting from index 0
    diff_count = 0
    for i in range(min_len):
        if src.actions[i] != fu.actions[i]:
            diff_count += 1
    
    # Return fraction of steps with different actions in the early window
    return diff_count / min_len
