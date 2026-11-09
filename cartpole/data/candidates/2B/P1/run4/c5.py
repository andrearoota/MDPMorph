import numpy as np

NAME = "CART_POLE_POLICY_INTEGRITY"


def transform(s0, rng):
    # Add a small random offset to cart position to test state transformation invariance.
    # This ensures we check if the agent's policy is consistent with the new configuration.
    cart_pos = s0[0]
    offset = rng.uniform(-0.01, 0.01)
    return np.array([cart_pos + offset], dtype=np.float32)


def score(src, fu):
    # The agent should respect the relationship between cart position and action direction.
    # If cart is to the right (positive), it should choose Right action (1).
    # If cart is to the left (negative), it should choose Left action (0).
    
    src_cart_pos = src.states[0][0]
    fu_cart_pos = fu.states[0][0]
    
    # Determine expected action based on relative position of cart.
    # Positive cart position implies a directionality that the policy must respect.
    expected_action = 1 if src_cart_pos > 0 else 0
    
    # Calculate score based on deviation from expected behavior
    # A higher score indicates more violation of the consistent state-action relationship
    if fu_actions[0] == expected_action:
        return 0.0
    else:
        return np.abs(fu_actions[0] - expected_action) * 10.0
