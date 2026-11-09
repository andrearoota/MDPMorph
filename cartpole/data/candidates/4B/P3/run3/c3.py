import numpy as np

NAME = "SmallPerturbationActionConsistency"


def transform(s0, rng):
    # Add small random perturbation to each dimension of the initial state.
    # This tests if the agent's decision policy is stable against minor state variations.
    # A well-trained deterministic agent should pick the same action for nearly identical states.
    epsilon = 0.01
    delta = rng.normal(0, epsilon, size=4)
    return (s0 + delta).copy()


def score(src, fu):
    # Check if the first action chosen by the agent is identical for both episodes.
    # Since the initial states are nearly identical and in a stable region, 
    # a correct trained agent will choose the same action at step 0.
    # Returns 0.0 if satisfied, 1.0 if violated.
    if src.actions[0] == fu.actions[0]:
        return 0.0
    else:
        return 1.0
