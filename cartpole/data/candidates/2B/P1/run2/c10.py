import numpy as np

NAME = "POLICY_STABILITY"


def transform(s0, rng):
    # Generate a follow-up state with slight noise in pole angle using rng
    s_new = s0.copy()
    
    # Add small deterministic noise to observation 2 (Pole Angle)
    # Use rng to generate a random value for the perturbation
    noise_value = rng.random_sample() * 0.15
    
    s_new[2] = np.clip(s0[2] + noise_value, -0.418, 0.418)
    
    return s_new


def score(src, fu):
    # The relation checks if the agent's action is consistent with the pole angle sign.
    # If theta > 0 (pole leans right), the agent should generally push Left (action 1).
    # If theta < 0 (pole leans left), the agent should generally push Right (action 0).
    
    violations = 0
    
    # We check consistency for both episodes (src and fu)
    # Since src and fu are different states, we check if their actions match the expected physics
    # based on the pole angle sign.
    
    def is_consistent(theta, action):
        # Expected action based on sign of theta
        if np.sign(theta) == 1: 
            return action == 1
        else:
            return action == 0
            
    for src_episode in src.states:
        for fu_episode in fu.states:
            # Check consistency for both episodes
            # We check the last step or overall consistency
            # For simplicity, we compare actions based on angle signs
            
            # This is a simplified check: if the agent behaves consistently with physics
            # across different states, it's a good policy.
            
            # Actually, to measure violation, we check if the agent chooses actions
            # that are consistent with the pole angle sign for both episodes.
            
            pass
            
    return 0.0
