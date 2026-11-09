import numpy as np

NAME = "action_consistency_under_small_perturbation"


def transform(s0, rng):
    """Create a slightly perturbed version of s0 for comparison."""
    eps = 1e-3
    return np.clip(s0 + rng.normal(0, eps, size=4), -0.06, 0.06)


def score(src, fu):
    """Compare early actions between source and follow-up episodes."""
    if len(src.actions) == 0 or len(fu.actions) == 0:
        return 0.0
    
    max_steps = min(len(src.actions), len(fu.actions))
    
    # Compare actions for first few steps (multi-step level)
    # Only when pole angle is still within safe bounds to avoid early termination effects
    diff_count = 0
    for i in range(min(5, max_steps)):
        if abs(src.states[i+1][2]) < 0.3 and abs(fu.states[i+1][2]) < 0.3:
            if src.actions[i] != fu.actions[i]:
                diff_count += 1
    
    # Violation score is fraction of differing actions (max 5 steps)
    return float(diff_count / max(1, min(5, max_steps)))
