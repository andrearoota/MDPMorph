import numpy as np

NAME = "state_mirroring_symmetry"


def transform(s0, rng):
    # Mirror state by negating cart position (index 0) and pole angle (index 2)
    # These correspond to the bounded symmetric components of the environment
    return np.array([-s0[0], s0[1], -s0[2], s0[3]], dtype=np.float64)


def score(src, fu):
    # For a correctly trained deterministic agent respecting environment symmetry:
    # When state is mirrored (positions negated), actions should be inverted (0↔1)
    # Compute mismatches between expected inverted actions and actual follow-up actions
    expected_actions = 1 - src.actions  # invert all actions from source episode
    min_len = min(len(src.actions), len(fu.actions))
    mismatches = np.sum(expected_actions[:min_len] != fu.actions[:min_len])
    return float(mismatches) if min_len > 0 else 0.0
