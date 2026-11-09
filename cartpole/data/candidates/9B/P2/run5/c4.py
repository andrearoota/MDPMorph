import numpy as np

NAME = "perturbation_stability"


def transform(s0, rng):
    """Create a slightly perturbed initial state to test policy stability."""
    # Add small random perturbation (within reasonable bounds)
    perturbation = 0.01 * rng.standard_normal(4)
    return s0 + perturbation


def score(src, fu):
    """Measure how strongly the relation is violated based on episode similarity."""
    # Compute differences in key trace properties
    length_diff = abs(src.length - fu.length)
    
    # Compare action sequences (handle different lengths gracefully)
    min_len = min(len(src.actions), len(fu.actions))
    action_divergence = np.sum(np.abs(src.actions[:min_len] - fu.actions[:min_len]))
    
    # Compare reward accumulation
    reward_diff = abs(src.rewards.sum() - fu.rewards.sum())
    
    # Normalize by maximum possible values to get a similarity score
    max_actions = min_len * 1.0
    max_rewards = min(src.length, fu.length)
    
    # Return weighted sum of differences (higher = more violated)
    return (length_diff + action_divergence + reward_diff) / max(1.0, min(max_actions, max_rewards))
