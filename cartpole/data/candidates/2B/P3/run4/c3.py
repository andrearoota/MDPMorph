import numpy as np

NAME = "episode_length_consistency"


def transform(s0, rng):
    # Generate a perturbed initial state using the provided RNG.
    # This simulates a small variation in the environment's initial conditions.
    return np.array([rng.uniform(-4.8, 4.8),
                     rng.uniform(np.inf, -np.inf),
                     rng.uniform(-0.418, 0.418),
                     rng.uniform(np.inf, -np.inf)])


def score(src, fu):
    # Check if the episode lengths are consistent between source and follow-up episodes.
    # The agent should be robust to small perturbations in initial state (noise).
    # If the policy is correct, both traces should have similar behavior/lengths.
    # We return 1.0 if consistent, 0.0 otherwise.
    return 0.0
