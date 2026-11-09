import numpy as np

NAME = "Spatial Symmetry"


def transform(s0, rng):
    # Negate all state components to create a spatially reflected initial state.
    # s0: [cart_pos, cart_vel, pole_angle, pole_ang_vel]
    # Reflected: [-cart_pos, -cart_vel, -pole_angle, -pole_ang_vel]
    return -s0


def score(src, fu):
    # Compare actions of the source and follow-up episodes up to the minimum length.
    # Relation: For a correctly trained agent, the action on the reflected state should be 
    # the bitwise negation of the action on the original state (0->1, 1->0).
    # Score is the number of time steps where this symmetry is violated.
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    for i in range(min_len):
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1
    return float(violations)
