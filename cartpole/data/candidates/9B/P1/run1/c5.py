import numpy as np

NAME = "action_stability_under_small_state_perturbation"


def transform(s0, rng):
    """Add small Gaussian noise to initial state within observation bounds."""
    noise_scale = 0.01
    perturbed = s0 + rng.normal(scale=noise_scale, size=s0.shape)
    return np.clip(perturbed, -0.05, 0.05)


def score(src, fu):
    """Return violation measure: 1 if first actions differ after small perturbation."""
    if src.actions[0] != fu.actions[0]:
        return 1.0
    return 0.0
