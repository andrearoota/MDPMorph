import numpy as np

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    # Apply spatial and angular symmetry to the initial state.
    # Mirroring the state corresponds to flipping the coordinate system horizontally.
    # A correct agent should respond with inverted actions (0 <-> 1) in this mirrored state.
    return np.array([-s0[0], -s0[1], -s0[2], -s0[3]])


def score(src, fu):
    # Check if the follow-up episode's actions are bitwise negations of the source episode's actions.
    # src.actions[i] should equal 1 - fu.actions[i] for all steps i.
    
    min_len = min(src.length, fu.length)
    mismatch_count = 0
    
    for i in range(min_len):
        expected_action = 1 - src.actions[i]
        if fu.actions[i] != expected_action:
            mismatch_count += 1
            
    return float(mismatch_count)
