import numpy as np

NAME = "Symmetry of Initial Pole Tilt Action"


def transform(s0, rng):
    # Create a mirrored state by flipping the signs of the pole angle and angular velocity.
    # The cart position and velocity remain unchanged to isolate the symmetry test.
    new_s = s0.copy()
    new_s[2] = -s0[2]
    new_s[3] = -s0[3]
    return new_s


def score(src, fu):
    # Retrieve the first action taken in each episode.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # Check the initial pole angle magnitude to decide if symmetry is expected.
    theta_src = abs(src.states[0][2])
    
    # For a correctly trained agent, actions should be bitwise inverses for non-zero tilt.
    # If the tilt is negligible, both agents may choose the neutral action (0).
    # A violation occurs if actions are identical while the initial tilt was significant.
    if theta_src > 1e-6 and a_src == a_fu:
        return 1.0
    else:
        return 0.0
