import numpy as np
import math

NAME = "first_action_consistency_with_initial_pole_angle"


def transform(s0, rng):
    # Generate a follow-up state with slightly perturbed angular velocity
    angle_vel = s0[3]
    perturbation = rng.uniform(-1e-4, 1e-4)
    new_pole_ang_vel = angle_vel + perturbation
    
    # Ensure values are within valid ranges (optional but good practice)
    # Clamp to avoid out-of-bounds states in the environment
    return np.array([s0[0], s0[1], s0[2], new_pole_ang_vel])


def score(src, fu):
    # src and fu are episodes (Trace objects)
    # Extract actions for the first step
    src_actions = src.actions[0]
    fu_actions = fu.actions[0]
    
    def get_expected_action(angle_vel):
        # If pole_ang_vel > 0, action should be 0 (push left)
        # If pole_ang_vel < 0, action should be 1 (push right)
        return -angle_vel[3]

    expected_src = int(get_expected_action(src.actions[0]))
    expected_fu = int(get_expected_action(fu.actions[0]))
    
    score = abs(expected_src - expected_fu)
    return score
