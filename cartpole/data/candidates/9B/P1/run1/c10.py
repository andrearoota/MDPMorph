import numpy as np
import math

NAME = "symmetry_invariance"


def transform(s0, rng):
    # Negate all state variables to create a mirrored physical scenario.
    # A correctly trained agent should exhibit symmetric behavior (action flip).
    return -s0


def score(src, fu):
    # Check if episode lengths match (physics symmetry)
    length_diff = abs(src.length - fu.length)
    
    # If lengths differ, it's a severe violation of the environment's time-invariant physics under sign-flip.
    if length_diff > 0:
        return float('inf')
        
    # Check if actions are flipped (policy symmetry).
    # Actions are 0 or 1. We expect a_src + a_fu == 1 for every step.
    action_sum = src.actions + fu.actions
    # Violation is how much sum deviates from 1.
    action_violation = np.sum(np.abs(action_sum - 1.0))
    
    return length_diff + action_violation
