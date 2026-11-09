import numpy as np
import math

NAME = "perturbation_action_consistency"


def transform(s0, rng):
    """Add small random perturbation to each observation."""
    epsilon = 0.01
    return s0 + rng.uniform(-epsilon, epsilon, size=s0.shape)


def score(src, fu):
    """Measure action inconsistency under small perturbations."""
    # Compare first few actions where episodes are most similar
    num_steps = min(len(src.actions), len(fu.actions))
    
    # Count total action differences (each action is 0 or 1)
    action_diff = sum(abs(src.actions[i] - fu.actions[i]) 
                      for i in range(num_steps))
    
    # Also account for episode length difference
    length_diff = abs(src.length - fu.length)
    
    # Normalize: max action diff per step is 1, length can be up to 500
    return action_diff + min(length_diff / 500.0, 1.0)
