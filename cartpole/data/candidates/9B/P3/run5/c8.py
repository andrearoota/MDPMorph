import numpy as np

NAME = "action_consistency_for_similar_states"


def transform(s0, rng):
    """Create a follow-up state with small random perturbation."""
    eps = 0.01  # Small perturbation magnitude
    s0_prime = s0 + rng.normal(scale=eps, size=s0.shape)
    return s0_prime.clip(-0.4, 0.4)


def score(src, fu):
    """Measure violation of action consistency between similar starting states."""
    # Compare first actions from source and follow-up episodes
    a_src = src.actions[0] if len(src.actions) > 0 else None
    a_fu = fu.actions[0] if len(fu.actions) > 0 else None
    
    if a_src is None or a_fu is None:
        return 0.0
    
    # For similar states, actions should be identical for deterministic agent
    # If weights are corrupted, small state changes could flip the action decision
    violation = float(a_src != a_fu) * 1.0 + 0.5  # Scale to reasonable range
    
    return violation
