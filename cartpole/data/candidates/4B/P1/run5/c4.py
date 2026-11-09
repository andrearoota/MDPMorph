import numpy as np

NAME = "Symmetric State Action Inversion"


def transform(s0, rng):
    # Flip the sign of all state variables to create a mirrored physical system.
    # This reflects the pole angle and cart position, requiring opposite actions.
    return -s0.copy()


def score(src, fu):
    # The relation expects actions to be bitwise inverses (0 vs 1) for symmetric states.
    # We count steps where the agent chooses the same action instead of opposite.
    min_len = min(len(src), len(fu))
    matches = 0
    for i in range(min_len):
        if src.actions[i] == fu.actions[i]:
            matches += 1
    return float(matches)
