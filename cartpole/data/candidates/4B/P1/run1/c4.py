import numpy as np
import math

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    # Apply spatial inversion to all state variables: x, vx, theta, omegatheta -> -x, -vx, -theta, -omegatheta
    # This creates a mirrored initial condition.
    return -s0


def score(src, fu):
    # If episode lengths differ, the symmetry is violated.
    if src.length != fu.length:
        return 999.0

    total_error = 0.0
    T = src.length
    
    for t in range(T):
        # Check state trajectory symmetry: fu.states[t] should be -src.states[t].
        # Sum of absolute differences between s and -s measures the magnitude of error.
        total_error += np.sum(np.abs(fu.states[t] + src.states[t]))
        
        # Check action sequence symmetry: fu.actions[t] should be 1 - src.actions[t].
        if not (fu.actions[t] == 1 - src.actions[t]):
            total_error += 2.0
            
    return total_error
