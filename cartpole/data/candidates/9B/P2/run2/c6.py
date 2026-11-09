import numpy as np

NAME = "cartpole_symmetry_action"


def transform(s0, rng):
    # Exploit environment symmetry: negating all state components corresponds to 
    # a mirrored physical configuration. A correctly trained policy should produce 
    # the bitwise inverse action for these states.
    return -s0.copy()


def score(src, fu):
    # Count the number of steps where the actions do not match the expected symmetry.
    # For a correct agent, this count should be low (allowing for small noise effects).
    # A corrupted agent will likely violate this symmetry frequently.
    mismatch_count = 0
    min_len = min(len(src), len(fu))
    for i in range(min_len):
        # Expected relation: action at mirrored state is opposite of source action.
        if src.actions[i] != 1 - fu.actions[i]:
            mismatch_count += 1
    return float(mismatch_count)
