import numpy as np

NAME = "pole_tilt_action_symmetry"


def transform(s0, rng):
    """Flip pole angle and angular velocity to test action symmetry under tilt direction flip."""
    s0_prime = s0.copy()
    s0_prime[2] = -s0_prime[2]  # Pole angle
    s0_prime[3] = -s0_prime[3]  # Pole angular velocity
    return s0_prime


def score(src, fu):
    """Check if initial action flips when pole tilt direction is flipped.
    
    For a correctly trained agent, flipping the pole tilt should cause
    the opposite action at step 0. Returns 0 if relation holds, positive value otherwise.
    """
    expected_action = 1 - src.actions[0]
    return float(abs(fu.actions[0] - expected_action))
