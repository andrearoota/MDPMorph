import numpy as np
import math

NAME = "reduce_pole_angle_magnitude"


def transform(s0, rng):
    # Transform s0 to a state where the pole angle is flipped (sign change).
    # This tests if the agent respects symmetry invariance of the policy.
    # The new state should be a valid observation space value.
    new_state = s0.copy()
    new_state[2] = -s0[2]
    # Clamp angle to valid range based on environment description (±12° is termination, ±24° is allowed)
    if new_state[2] > 0.418:
        new_state[2] = 0.418
    elif new_state[2] < -0.418:
        new_state[2] = -0.418
    # Ensure pole angular velocity is consistent (if not, it's a valid state)
    # We keep the original velocity for consistency with physics simulation
    # However, since we only return an initial state, we must ensure it's valid.
    # The prompt says "returns the follow-up initial state".
    # Let's just copy s0 but flip the angle.
    new_state[3] = -s0[3]
    return np.array([new_state[0], new_state[1], new_state[2], new_state[3]])


def score(src, fu):
    # Calculate how many steps the agent violates the relation.
    src_states = src.states
    fu_states = fu.states
    
    violations = 0
    total_steps = len(src.actions)
    
    for i in range(len(src_states)):
        if i + 1 < len(fu_states):
            theta_curr = src_states[i][2]
            theta_next = fu_states[i + 1][2]
            
            # Check if the agent reduces the magnitude of the pole angle
            if abs(theta_next) > abs(theta_curr):
                violations += 1
    
    # Score is the ratio of violations to total steps (0 to 1)
    score = violations / total_steps * 100 if total_steps > 0 else 0.0
    
    return score
