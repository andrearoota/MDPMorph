import numpy as np
import math

NAME = "PoleAngleActionConsistency"


def transform(s0, rng):
    # Return a new initial state where the pole angle is transformed via noise
    # while preserving the observation space bounds
    theta_new = s0[2] + rng.uniform(-1.0, 1.0)
    return np.array([s0[0], s0[1], theta_new % (2 * np.pi), s0[3]])


def score(src, fu):
    # Check that the source episode and follow-up episode both satisfy the
    # physical invariant: if pole angle > 0, action must be 1.
    # This is a metamorphic relation to detect agent behavior change.
    
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Get initial pole angles (from observations)
    # Note: Observation index 2 is Pole Angle
    src_angle = src.states[0, 2]
    fu_angle = fu.states[0, 2]
    
    # Check physical invariant for source
    if src_angle > 0:
        assert src_action == 1, f"Source agent violated physics (angle > 0 but action != 1)"
    
    # Check physical invariant for follow-up
    if fu_angle > 0:
        assert fu_action == 1, f"Follow-up agent violated physics (angle > 0 but action != 1)"
        
    return 0.0
