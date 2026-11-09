import numpy as np

NAME = "InitialStateRobustness"


def transform(s0, rng):
    # Apply a small random perturbation to the initial state s0 using the provided RNG.
    # This tests whether the agent's policy is stable with respect to minor state changes at the start of an episode.
    eps = 1e-4
    noise = rng.random(4) * eps
    return s0 + noise


def score(src, fu):
    # Check if the first action taken is consistent between source and follow-up episodes.
    # For a robustly trained deterministic agent, small perturbations to the initial state
    # should not cause a change in the action at step 0 (assuming the state is not on a decision boundary).
    # If actions differ, it indicates high sensitivity/corruption in the policy.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
