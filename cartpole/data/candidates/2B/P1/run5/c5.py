import numpy as np
import math

NAME = "ActionConsistency"


def transform(s0, rng):
    # Generate a new state by perturbing the cart position (index 0) with noise from rng.
    # This tests if the agent behaves consistently across mirrored initial states.
    s0_copy = s0.copy()
    s0_copy[0] += rng.uniform(-0.1, 0.1)
    return s0_copy


def score(src, fu):
    # Compare actions on source and follow-up episodes to check consistency with physics.
    # If the agent chooses different actions for mirrored states due to corruption, it's a violation.
    src_state_0 = src.states[0]
    fu_state_0 = fu.states[0]

    # Get actions on initial state
    act_src_0 = src.actions[0]
    act_fu_0 = fu.actions[0]

    # Check if actions are consistent with physics (same action for mirrored states)
    # A difference in action implies inconsistency, suggesting potential corruption.
    if abs(act_src_0 - act_fu_0) > 0.5:
        return 1.0
    else:
        return 0.0
