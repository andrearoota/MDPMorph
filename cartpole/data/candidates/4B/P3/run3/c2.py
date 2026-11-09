import numpy as np

NAME = "Action Determinism Consistency"


def transform(s0, rng):
    # Return an identical copy of the source initial state.
    # This ensures that the agent receives the same input, allowing us to verify
    # if its deterministic policy produces the same action at step 0.
    return s0.copy()


def score(src, fu):
    # The relation holds if both agents choose the same action for the identical initial state.
    # Since the starting state is guaranteed to be valid (within termination bounds),
    # both episodes will have at least one action recorded.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    return 0.0
