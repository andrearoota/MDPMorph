import numpy as np
import math

NAME = "action_angle_sign_consistency"


def transform(s0, rng):
    # Generate follow-up state using provided RNG to introduce noise.
    # This simulates a corrupted or perturbed version of the source test case.
    s0_prime = s0.copy()
    # Add small random noise to cart position and pole angle components
    s0_prime[0] += rng.uniform(-0.1, 0.1)
    s0_prime[2] += rng.uniform(-0.1, 0.1)
    return s0_prime


def score(src, fu):
    # Check if the agent's actions respect the pole angle sign rule for both episodes.
    # Correct agents should not take actions that violate the physics intuition (e.g., pushing opposite to angle sign).
    # If src or fu violates this, score > 0 (violated).
    
    # Extract actions and angles from source episode
    src_actions = src.actions[0]
    src_angles = src.states[:, 2]
    
    # Check source trace
    src_violated = False
    for i in range(src_lengths):
        if src_angles[i] > 0 and src_actions[i] != 1:
            src_violated = True
        elif src_angles[i] < 0 and src_actions[i] != 0:
            src_violated = True
    
    # Check follow-up trace (using fu)
    fu_actions = fu.actions[0]
    fu_angles = fu.states[:, 2]
    
    fu_violated = False
    for i in range(fu_lengths):
        if fu_angles[i] > 0 and fu_actions[i] != 1:
            fu_violated = True
        elif fu_angles[i] < 0 and fu_actions[i] != 0:
            fu_violated = True
    
    # If either trace violates the rule, score is high (violated)
    if src_violated or fu_violated:
        return tau + 1.0 if src_violated else 1.5 if fu_violated else 2.0
    
    # Score 0 if both traces are consistent with physics
    return 0.0
