import numpy as np

NAME = "Symmetric Start State Action Flip"


def transform(s0, rng):
    # Negate all components of the initial state to create a symmetric follow-up test case.
    # The CartPole physics are symmetric with respect to left/right and forward/backward.
    # A correctly trained policy should choose the opposite action for the mirrored state.
    return -s0.copy()


def score(src, fu):
    # Retrieve the initial states from the traces (first row of states array).
    src_s0 = src.states[0]
    fu_s0 = fu.states[0]
    
    # Check if the source start state is effectively zero. 
    # Since transform negates s0, if src_s0 is ~0, then fu_s0 is also ~0.
    # In this singularity case (s == -s), the agent must choose the same action.
    if np.linalg.norm(src_s0) < 1e-4:
        if src.actions[0] != fu.actions[0]:
            return 1.0
        else:
            return 0.0
    
    # For non-zero states, symmetry dictates opposite actions (0 vs 1).
    # The sum of actions should be exactly 1.
    action_sum = src.actions[0] + fu.actions[0]
    if action_sum == 1:
        return 0.0
    else:
        return 1.0
