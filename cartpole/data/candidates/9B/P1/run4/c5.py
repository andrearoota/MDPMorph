import numpy as np

NAME = "Symmetry"


def transform(s0, rng):
    # Flip angle and angular velocity signs to check for physical symmetry in policy.
    s_prime = s0.copy()
    s_prime[2] = -s0[2]
    s_prime[3] = -s0[3]
    return s_prime


def score(src, fu):
    # Check if actions are opposite (sum to 1) and episode lengths match.
    # Correct agent should satisfy action(s) + action(-angle) == 1 (opposite force).
    # Score is 0 for correct relation, >0 for violation.
    try:
        src_a = src.actions[0]
        fu_a = fu.actions[0]
    except IndexError:
        return float('inf') # Handle empty actions

    action_violation = abs(src_a + fu_a - 1)
    length_violation = abs(src.length - fu.length)
    
    return action_violation + length_violation
