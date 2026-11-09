import numpy as np

NAME = "state_sign_symmetry"


def transform(s0, rng):
    # Flip signs of cart position (index 0) and pole angle (index 2)
    # Keep velocities unchanged to preserve realistic dynamics
    s0_prime = s0.copy()
    s0_prime[0] = -s0_prime[0]  # Cart position
    s0_prime[2] = -s0_prime[2]  # Pole angle
    return s0_prime


def score(src, fu):
    # Compare actions at corresponding time steps when states are sign-flipped
    # For a correct agent: if src state has (x, v, θ, ω) and fu has (-x, v, -θ, ω),
    # the actions should be opposite due to symmetry in CartPole physics
    score = 0.0
    
    min_steps = min(len(src.actions), len(fu.actions))
    
    for t in range(min_steps):
        if src.states[t][0] != 0 and fu.states[t][0] == -src.states[t][0]:
            # States are sign-flipped versions of each other
            expected_action_opposite = (src.actions[t] + fu.actions[t]) % 2
            if expected_action_opposite != 1:
                score += 1.0
    
    return score
