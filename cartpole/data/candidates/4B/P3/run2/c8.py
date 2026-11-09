import numpy as np

NAME = "Action consistency under small perturbation"


def transform(s0, rng):
    # Add small random noise to the initial state to generate a follow-up test case.
    # This tests if the deterministic policy produces the same action for states that are very close.
    # A trained agent should be stable in this region; a corrupted one might not be.
    noise = rng.normal(0, 0.01, size=4) * 2
    s0_prime = s0 + noise
    return np.clip(s0_prime, -1.0, 1.0).astype(np.float64)


def score(src, fu):
    # Check if the first action is consistent between source and follow-up episodes.
    # Since the agent policy is deterministic, similar inputs should yield similar outputs.
    # A violation occurs if the actions differ despite the states being nearly identical.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
