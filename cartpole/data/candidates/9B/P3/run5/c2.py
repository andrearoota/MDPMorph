import numpy as np

NAME = "action_consistency_nearby_states"


def transform(s0, rng):
    """Create a slightly perturbed initial state to test policy stability."""
    epsilon = 0.01
    perturbation = rng.uniform(-epsilon, epsilon, s0.shape)
    return (s0 + perturbation).clip(-4.8, 4.8)


def score(src, fu):
    """Measure action disagreement between source and follow-up episodes."""
    # Compare actions at matching time steps where both episodes are still running
    min_len = min(len(src.actions), len(fu.actions))
    
    # Count positions where actions differ in the first few steps (most informative)
    disagreement = np.sum(src.actions[:min_len] != fu.actions[:min_len])
    
    # Normalize by number of compared steps
    if min_len > 0:
        return float(disagreement / min_len)
    else:
        return 1.0
