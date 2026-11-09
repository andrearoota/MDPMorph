import numpy as np

NAME = "Action consistency under small state perturbation"


def transform(s0, rng):
    # Add small Gaussian noise to the initial state to create a follow-up test case 
    # that is close to the source but distinct. This tests if the policy is locally continuous.
    eps = 0.01
    noise = rng.normal(0, eps, size=4)
    return s0 + noise


def score(src, fu):
    # For a correctly trained deterministic agent, actions should be consistent 
    # for very similar states (within the perturbation range). A corrupted 
    # network may output different actions for nearly identical inputs.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
