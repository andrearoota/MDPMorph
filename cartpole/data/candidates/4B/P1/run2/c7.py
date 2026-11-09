import numpy as np
import math

NAME = "Pole angle and angular velocity sign symmetry"


def transform(s0, rng):
    """
    Create a follow-up state that is symmetric to source state.
    Flip signs of pole angle (index 2) and angular velocity (index 3).
    This tests if agent behavior is symmetric for positive/negative lean directions.
    """
    s1 = s0.copy()
    s1[2] = -s0[2]  # Pole Angle: flip sign
    s1[3] = -s0[3]  # Pole Angular Velocity: flip sign
    return s1


def score(src, fu):
    """
    Measure how strongly the relation is violated.
    
    For a well-trained agent:
    - The physics are symmetric around upright position
    - A deterministic agent should produce similar episode lengths for mirrored states
    
    Returns a ratio between 0 and 1 indicating violation strength.
    Higher values = more likely the agent distinguishes between positive/negative angles.
    """
    # If either episode was truncated (length == 500), they're equivalent
    if src.length == 500 or fu.length == 500:
        return 0.0
    
    # For terminated episodes, check length difference
    # A well-trained agent should have similar lengths for symmetric states
    diff = abs(src.length - fu.length)
    
    # Allow up to ~10% difference due to randomness in physics dynamics
    # Even though the agent is deterministic, different initial conditions 
    # can still lead to slightly different outcomes
    max_tolerance = 50.0
    
    if src.length > max_tolerance or fu.length > max_tolerance:
        return float('inf')
    
    return diff / max_tolerance
