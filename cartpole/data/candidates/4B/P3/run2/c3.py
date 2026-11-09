import numpy as np

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    # Negate all state components to create a mirrored physical situation.
    # The CartPole environment dynamics are symmetric under state inversion and action flipping.
    return -s0.copy()


def score(src, fu):
    # Check if the agent's first action respects the symmetry: 
    # Action in follow-up (mirrored state) should be 1 minus Action in source.
    # If src takes action 0 (Left), fu should take action 1 (Right).
    if len(src.actions) > 0 and len(fu.actions) > 0:
        return float(1.0 if src.actions[0] + fu.actions[0] != 1 else 0.0)
    else:
        return 0.0
