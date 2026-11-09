import numpy as np

NAME = "State-Action Symmetry"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored test case.
    # This flips position, velocity, angle, and angular velocity relative to the origin.
    return -s0.copy()


def score(src, fu):
    # A correctly trained agent should respect the symmetry of the environment.
    # In a mirrored state (-S), the optimal action should be the mirror action (1-a).
    # We count mismatches in actions and differences in episode lengths to measure violation.
    
    violation_score = 0.0
    
    # Check action symmetry for all common steps between source and follow-up episodes.
    min_steps = min(len(src.actions), len(fu.actions))
    for i in range(min_steps):
        # If the original action is 0 (Left), mirrored state should require Action 1 (Right) to maintain symmetry.
        if src.actions[i] != (1 - fu.actions[i]):
            violation_score += 1.0
            
    # Add penalty for different episode lengths, indicating trajectory length mismatch.
    length_diff = abs(float(src.length) - float(fu.length))
    violation_score += length_diff
    
    return violation_score
