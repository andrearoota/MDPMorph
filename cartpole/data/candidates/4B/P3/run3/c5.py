import numpy as np

NAME = "CartPole Position Invariance"


def transform(s0, rng):
    # Create a copy of the initial state to avoid modifying the original input
    s0_new = s0.copy()
    
    # Shift the cart position (index 0) by a small random amount.
    # The starting state is within (-0.05, 0.05), so adding a shift in (-0.2, 0.2)
    # keeps it safely within the valid Cart Position range (-4.8, 4.8).
    shift = rng.uniform(-0.2, 0.2)
    s0_new[0] += shift
    
    return s0_new


def score(src, fu):
    # The relation is: For a correctly trained agent, the initial action should be
    # invariant to small shifts in cart position, as long as boundaries are not hit.
    # We compare the first action taken by the agent in both episodes.
    
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Return the difference (0 if same, 1 if different).
    # A correctly trained agent should have score 0.
    return float(abs(src_action - fu_action))
