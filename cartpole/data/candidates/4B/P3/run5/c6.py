import numpy as np

NAME = "Local Action Stability"


def transform(s0, rng):
    # Add small random noise to the initial state to create a follow-up test case.
    # The noise magnitude is kept very small (1e-6) so that a stable, trained agent
    # should produce the same action, but a corrupted or unstable agent might not.
    noise = rng.uniform(-1e-6, 1e-6, size=s0.shape)
    return s0 + noise


def score(src, fu):
    # Check if the first action taken is consistent between the source and follow-up episodes.
    # For a robust agent, small perturbations to the initial state should not flip the action.
    # A violation (score > 0) indicates instability or corruption in the policy.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
