import numpy as np

NAME = "action_similarity_under_small_perturbation"


def transform(s0, rng):
    # Create a slightly perturbed version of the initial state
    # Only perturb components that are finite and within valid ranges
    s0_copy = s0.copy()
    
    # Add small noise to each component (within safe bounds)
    for i in range(4):
        if not np.isinf(s0[i]):
            perturbation = rng.uniform(-0.01, 0.01)
            s0_copy[i] = np.clip(s0_copy[i] + perturbation, -4.8, 4.8)
    
    return s0_copy


def score(src, fu):
    # For a well-trained deterministic agent, similar initial states should produce
    # similar action sequences. We measure the normalized difference in actions.
    # A corrupted agent might make completely different decisions for similar states.
    
    if len(src.states) == 0 or len(fu.states) == 0:
        return 0.0
    
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Compute action sequence similarity (using normalized L1 distance)
    min_len = min(len(src_actions), len(fu_actions))
    
    if min_len == 0:
        return 0.0
    
    # Align actions by length and compute difference
    action_diff = np.sum(np.abs(src_actions[:min_len] - fu_actions[:min_len])) / min_len
    
    # Normalize by maximum possible difference (1.0 for binary actions)
    normalized_diff = action_diff
    
    return float(normalized_diff)
