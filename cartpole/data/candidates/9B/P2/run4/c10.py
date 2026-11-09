import numpy as np

NAME = "action_consistency_under_cart_position_perturbation"


def transform(s0, rng):
    # Perturb cart position by a small amount while keeping other states unchanged
    # This creates a related test case that should produce similar behavior from the agent
    delta = 0.1 if rng.random() < 0.5 else -0.1
    s0_transformed = s0.copy()
    s0_transformed[0] += delta  # Cart position (index 0)
    return s0_transformed


def score(src, fu):
    # Compare actions taken in source vs follow-up episodes for similar states
    # Since both have independent noise in transitions, we focus on action choices at corresponding steps
    # A deterministic agent should produce consistent actions for related initial states
    
    # Normalize by episode length to avoid bias from different episode lengths
    max_len = min(len(src.actions), len(fu.actions))
    
    if max_len == 0:
        return 0.0
    
    # Calculate average absolute difference in actions at the same step indices
    action_diff = np.abs(src.actions[:max_len] - fu.actions[:max_len])
    
    # Return normalized violation score (scaled to be meaningful)
    return float(np.mean(action_diff))
