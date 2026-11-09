import numpy as np

NAME = "SymmetryActionConsistency"


def transform(s0, rng):
    # Negate all components of the initial state to create a spatially inverted state.
    # A correctly trained policy should learn that pushing left (0) in state s
    # is equivalent to pushing right (1) in state -s.
    return -s0


def score(src, fu):
    # Check if the first action in the source and follow-up episodes are bitwise negations.
    # src starts at s0, fu starts at -s0. For a correct agent, actions should be symmetric.
    # Due to independent noise in transitions (s_t), state symmetry is lost for t > 0.
    # Therefore, we only check the first step where states are guaranteed to be mirrored.
    if src.actions[0] != (1 - fu.actions[0]):
        return 1.0
    else:
        return 0.0
