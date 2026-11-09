import numpy as np

NAME = "State Inversion Action Symmetry"


def transform(s0, rng):
    # Negate all observations to create a physically symmetric initial state.
    # This transformation preserves the symmetry of the CartPole physics under reflection.
    return -s0.copy()


def score(src, fu):
    # Check if the action at step 0 is inverted relative to the source episode.
    # In a symmetric system, a correctly trained agent should choose opposite actions for negated states.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # Relation holds (score 0) if actions differ (one is 0, other is 1).
    # Relation violated (score 1) if actions are the same.
    if a_src + a_fu == 1:
        return 0.0
    else:
        return 1.0
