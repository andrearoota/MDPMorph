import numpy as np

NAME = "StateMirroring"

def transform(s0, rng):
    # Negate all components of the state to create a mirrored initial condition.
    # This tests if the agent respects the symmetry of the environment physics.
    return -s0

def score(src, fu):
    # If lengths differ, the relation is violated (different termination times).
    if src.length != fu.length:
        return 1e6
    
    # Calculate the maximum absolute difference between corresponding states across all time steps.
    # We check if fu.states[t] is approximately -src.states[t].
    diff = np.abs(fu.states + src.states)
    step_errors = np.sum(diff, axis=1)
    
    return float(np.max(step_errors))
