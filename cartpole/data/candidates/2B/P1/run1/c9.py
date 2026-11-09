import numpy as np
import math

NAME = "action_respects_pole_angle_sign"


def transform(s0, rng):
    # Generate a follow-up state by adding small random perturbation to observations.
    # This creates a related state that the agent should still try to balance.
    obs = s0.copy()
    noise_x = 0.1 * rng.uniform(0, 1)
    noise_v = 0.1 * rng.uniform(0, 1)
    obs[0] += noise_x
    obs[1] += noise_v
    
    return obs


def score(src, fu):
    # Check if the agent's action sequence is consistent with the pole angle sign.
    # If src violates this, score > 0.
    # If both episodes satisfy this, score = 0.
    
    def check_episode(ep):
        for i in range(len(ep.states)):
            theta = ep.states[i][2] * math.pi / 180 # Convert to degrees? No, use radians.
            # Check if action matches sign of angle.
            # If theta > 0, push left (a=1). If theta < 0, push right (a=0).
            expected_action = 1 if theta > 0 else 0
            actual_action = ep.actions[i]
            if abs(expected_action - actual_action) > 0:
                return True
        
        return False
    
    # Check both episodes. If either violates the rule, score > 0.
    # But I need to ensure that for a correctly trained agent, the rule holds.
    # So if both episodes satisfy the rule, score = 0.
    # If either episode violates, score > 0.
    
    src_violation = check_episode(src)
    fu_violation = check_episode(fu)
    
    if (src_violation or fu_violation):
        return 1.0
    
    return 0.0
