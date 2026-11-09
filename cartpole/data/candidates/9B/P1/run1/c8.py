import numpy as np
import math

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    # Create a symmetric test case by flipping signs of cart position and pole angle.
    # The CartPole physics is approximately symmetric around 0 for these observations,
    # so a correctly trained agent should produce mirror-image actions under this transformation.
    s1 = s0.copy()
    s1[0] = -s1[0]  # Cart position (symmetric around 0)
    s1[2] = -s1[2]  # Pole angle (symmetric around 0)
    return s1


def score(src, fu):
    # For a correctly trained deterministic agent respecting environmental symmetry,
    # actions in the transformed episode should be approximately the opposite of source.
    # A corrupted network with broken weights/activations would violate this pattern.
    
    # Expected actions under perfect symmetry: flip each action (0→1, 1→0)
    expected_actions = 1 - src.actions
    
    # Count mismatches between actual and expected actions
    action_mismatch = np.sum(expected_actions != fu.actions)
    
    # Normalize by source episode length to handle different termination times
    if src.length > 0:
        return float(action_mismatch / src.length)
    return 0.0
