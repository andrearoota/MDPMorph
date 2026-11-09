import numpy as np

NAME = "cart_position_shift_consistency"


def transform(s0, rng):
    # Shift cart position by a small constant while preserving other state components
    shift = 0.1
    s0_prime = s0.copy()
    s0_prime[0] += shift
    return s0_prime


def score(src, fu):
    # For a deterministic policy, actions should be identical in similar states
    # Count positions where source and follow-up differ in first 50 steps
    # A correctly trained agent will have matching actions (within noise tolerance)
    if src.length <= 0 or fu.length <= 0:
        return 0.0
    
    max_steps = min(src.length, fu.length, 50)
    diff_count = np.sum(src.actions[:max_steps] != fu.actions[:max_steps])
    
    # Normalize by number of steps compared
    violation_score = float(diff_count) / max_steps if max_steps > 0 else 0.0
    
    return violation_score
