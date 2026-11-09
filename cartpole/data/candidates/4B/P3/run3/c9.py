import numpy as np

NAME = "Symmetric Action Policy"


def transform(s0, rng):
    # Create a follow-up state by negating all components of the initial state.
    # This exploits the physical symmetry of the CartPole environment where flipping
    # the sign of state variables corresponds to mirroring the pole and cart.
    return -s0.copy()


def score(src, fu):
    # For a symmetric policy, the action taken at the mirrored initial state must be the opposite.
    # This relation checks if the actions at step 0 sum to 1 (i.e., 0+1 or 1+0).
    # The score is the deviation from this symmetry; 0 indicates perfect adherence.
    return abs(src.actions[0] + fu.actions[0] - 1)
