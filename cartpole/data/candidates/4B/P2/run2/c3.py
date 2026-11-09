import numpy as np

NAME = "ActionStability"


def transform(s0, rng):
    # Create a follow-up state by adding small random noise to the source state.
    # This tests if the agent's action at the first step is robust to small state perturbations.
    # We use the provided rng for randomness as required.
    eps = 0.01
    noise = rng.uniform(-eps, eps, size=s0.shape)
    return s0 + noise


def score(src, fu):
    # Check if the action taken at step 0 is different between source and follow-up episodes.
    # A correctly trained agent should be stable to small perturbations in the initial state,
    # meaning it should choose the same action for both perturbed states.
    # If actions differ, the relation is violated (score > tau).
    if src.actions[0] == fu.actions[0]:
        return 0.0
    else:
        return 1.0
