import numpy as np

NAME = "Symmetry of state inversion"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored starting condition.
    # This transformation preserves the valid starting range (-0.05, 0.05).
    return -s0.copy()


def score(src, fu):
    # For a correctly trained agent, the trajectory from the inverted state 
    # should be the exact negative of the original trajectory in states,
    # and the actions should be flipped (0 <-> 1) to compensate for the symmetry.
    
    total_diff = 0.0
    
    # Check if one episode is significantly shorter than the other (termination condition)
    if len(src.states) != len(fu.states):
        total_diff += abs(len(src.states) - len(fu.states))

    max_len = min(len(src.states), len(fu.states))
    
    for t in range(max_len):
        src_s = src.states[t]
        fu_s = fu.states[t]
        # Check state symmetry: fu.state[t] should equal -src.state[t]
        total_diff += np.sum(np.abs(src_s + fu_s))
        
        # Check action symmetry: fu.action[t] should be 1 - src.action[t]
        if t < len(src.actions) and t < len(fu.actions):
            diff = abs(src.actions[t] + fu.actions[t] - 1.0)
            total_diff += diff
            
    return float(total_diff)
