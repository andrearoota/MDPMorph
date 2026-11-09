import numpy as np
import math

NAME = "Nearby initial states produce identical first action"


def transform(s0, rng):
    """Add small random perturbation to each state component"""
    eps = 0.01
    transformed = s0.copy() + eps * rng.standard_normal(4)
    # Clip values to reasonable bounds for CartPole observation space
    transformed = np.clip(transformed, -2.0, 2.0)
    return transformed


def score(src, fu):
    """Score the difference in first actions between nearby starting states"""
    if src.length == 0 or fu.length == 0:
        return 0.0
    
    # For a correctly trained deterministic agent on nearby states, the first action should be identical
    # Actions are discrete (0 or 1), so any difference is significant
    diff = abs(src.actions[0] - fu.actions[0])
    
    # Return score: 0 if actions match, up to 2.0 if they differ (max violation)
    return float(diff * 2.0)
