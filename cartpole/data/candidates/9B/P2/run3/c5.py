import numpy as np

NAME = "symmetry_action_flip"


def transform(s0, rng):
    """Create a follow-up test case by negating cart position and pole angle."""
    s1 = s0.copy()
    s1[0] = -s0[0]  # Negate cart position
    s1[2] = -s0[2]  # Negate pole angle
    return s1


def score(src, fu):
    """Measure how many action mismatches violate the symmetry relation.
    
    For a correctly trained deterministic agent, actions should be flipped
    (0↔1) at each corresponding step when position/angle are negated.
    Each matching action indicates a violation of expected symmetry.
    """
    # Count positions where actions match instead of being inverted
    violations = np.sum(src.actions == fu.actions)
    return float(violations)
