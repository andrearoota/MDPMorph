import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Negate all state components to create a symmetric follow-up state.
    # This exploits the symmetry of the CartPole physics where reversing state
    # should result in reversing the optimal control action.
    return -s0.copy()


def score(src, fu):
    # Check if the initial actions are inverted (0 vs 1) for the symmetric states.
    # A correctly trained agent must output opposite actions for inverted observations.
    # Since step 0 depends only on the initial state (no transition noise), this is robust.
    if src.actions[0] + fu.actions[0] != 1:
        return 1.0
    return 0.0
