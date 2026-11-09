import numpy as np

NAME = "pole_angle_symmetry"


def transform(s0, rng):
    """Flip the sign of the pole angle to create a symmetric follow-up state."""
    s1 = s0.copy()
    s1[2] = -s0[2]  # Pole angle (index 2)
    return s1


def score(src, fu):
    """
    Check that the agent chooses opposite actions when pole angle is flipped.
    
    For a correct policy, if we compare actions at symmetric states,
    they should be different (mirror behavior). We compute how many
    time steps have symmetric pole angles where actions match incorrectly.
    """
    # Only consider steps where both source and follow-up are still alive
    min_len = min(src.length, fu.length)
    
    violations = 0
    for t in range(min_len):
        src_angle = src.states[t, 2]
        fu_angle = fu.states[t, 2]
        
        # Check if we're at symmetric states (pole angles have opposite signs)
        # Allow small tolerance for numerical precision
        is_symmetric = abs(src_angle + fu_angle) < 0.01
        
        if is_symmetric:
            # For symmetric states, actions should be different
            if src.actions[t] == fu.actions[t]:
                violations += 1
    
    # Normalize by number of symmetric state comparisons
    num_symmetric = sum(1 for t in range(min_len) 
                        if abs(src.states[t, 2] + fu.states[t, 2]) < 0.01)
    
    return (violations / max(num_symmetric, 1)) * min_len
