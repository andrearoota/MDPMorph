import numpy as np

NAME = "Cart Position Translation Invariance"


def transform(s0, rng):
    # Create a copy of the initial state to avoid modifying the original input
    s0_prime = s0.copy()
    # Shift the cart position (index 0) by +1.0 unit.
    # Since the starting cart position is in (-0.05, 0.05), the new position is in (0.95, 1.05).
    # This remains safely within the episode termination boundary of (-2.4, 2.4).
    # A correct agent's policy should be invariant to this shift as local dynamics depend on relative state.
    s0_prime[0] += 1.0
    return s0_prime


def score(src, fu):
    # Check invariance of the first action under cart position translation.
    # For a correct agent, shifting the cart position should not change the immediate decision.
    # We calculate the absolute difference between the actions taken at step 0.
    return float(abs(src.actions[0] - fu.actions[0]))
