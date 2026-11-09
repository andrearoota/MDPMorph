import numpy as np

NAME = "policy_continuity_under_small_perturbation"


def transform(s0, rng):
    """Add small random perturbation to test policy smoothness."""
    return s0 + 1e-3 * rng.standard_normal(4)


def score(src, fu):
    """Measure action difference between source and follow-up episodes.
    
    For a deterministic agent with a continuous policy function,
    similar initial states should lead to similar early actions.
    Larger differences indicate potential weight/activation corruption.
    """
    if len(src.actions) != len(fu.actions):
        return float('inf')  # Different episode lengths suggest instability
    
    return np.mean(np.abs(src.actions - fu.actions))
