import numpy as np

NAME = "Initial Action Stability"


def transform(s0, rng):
    # Add a small random perturbation to ensure the follow-up state is distinct but close to s0.
    # The starting state range (-0.05, 0.05) is well within the stability region of the pole.
    eps = 1e-5
    delta = rng.random(4) * 2 * eps - eps
    return (s0 + delta).copy()


def score(src, fu):
    # Check if the first actions are identical. A correct agent should take the same action for 
    # nearly identical initial states due to the continuity and stability of its policy.
    # Returns 0.0 if consistent (relation holds), 1.0 if inconsistent (relation violated).
    if src.actions[0] == fu.actions[0]:
        return 0.0
    else:
        return 1.0
