import numpy as np

NAME = "state_sign_flip_consistency"


def transform(s0, rng):
    """Negate all observations to create a related test case."""
    return -s0.copy()


def score(src, fu):
    """Check if actions are consistent with state sign flip symmetry.
    
    For a deterministic policy on CartPole with symmetric dynamics around zero,
    when initial state is negated, the action sequence should be inverted
    (action 0 becomes action 1 and vice versa) at corresponding time steps.
    """
    # Compare actions at matching time steps up to minimum length
    min_len = min(src.length, fu.length)
    
    violations = 0
    for t in range(min_len):
        expected_action = 1 - src.actions[t]
        if fu.actions[t] != expected_action:
            violations += 1
    
    # Normalize by number of steps compared
    return float(violations / min_len) if min_len > 0 else 0.0
