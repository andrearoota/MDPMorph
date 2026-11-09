import numpy as np

NAME = "CartPositionPerturbation"


def transform(s0, rng):
    """Create a related state by perturbing cart position only."""
    perturbation = rng.uniform(-0.1, 0.1)
    s1 = s0.copy()
    s1[0] += perturbation
    return s1


def score(src, fu):
    """Measure action inconsistency between source and follow-up episodes."""
    min_len = min(len(src.actions), len(fu.actions))
    if min_len == 0:
        return 0.0
    
    # Sum of absolute action differences across shared time steps
    action_diff = np.sum(np.abs(src.actions[:min_len] - fu.actions[:min_len]))
    
    # Normalize by number of compared steps (higher = more violated)
    return action_diff / min_len
