import numpy as np

NAME = "Symmetry Action Consistency"


def transform(s0, rng):
    """
    Mirrors the pole angle and angular velocity signs to create a symmetric state.
    A correctly trained agent should respond with opposite actions for these mirrored states.
    """
    return np.array([s0[0], s0[1], -s0[2], -s0[3]], dtype=float)


def score(src, fu):
    """
    Verifies that the first action respects the symmetry of the initial state.
    For non-zero tilt, actions should be opposite (sum to 1). For zero tilt, they should match.
    """
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # Check if initial angle is effectively zero
    if abs(src.states[0][2]) < 1e-6:
        # Upright state: actions should be identical
        return 1.0 if a_src != a_fu else 0.0
    else:
        # Tilted state: actions should be opposite (mirror image)
        return 1.0 if a_src + a_fu != 1.0 else 0.0
