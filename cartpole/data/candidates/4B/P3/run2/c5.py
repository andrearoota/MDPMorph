import numpy as np

NAME = "Symmetric State Action Flip"


def transform(s0, rng):
    # Transform the initial state by negating all components to create a mirrored test case.
    # This exploits the symmetry of the CartPole physics and reward function.
    return -s0.copy()


def score(src, fu):
    # Check if the agent respects the symmetry of the environment.
    # If states are identical (e.g., zero vector), actions must match (no violation).
    # Otherwise, mirrored state should elicit flipped action (0 <-> 1).
    
    # Compare initial states to handle the zero-state trivial case
    if np.allclose(src.states[0], fu.states[0]):
        return 0.0
    
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    
    # Violation score is 1.0 if actions match (symmetry broken), 0.0 otherwise.
    return float(a_src == a_fu)
