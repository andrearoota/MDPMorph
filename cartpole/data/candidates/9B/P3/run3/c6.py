import numpy as np

NAME = "action_consistency_with_state_perturbation"


def transform(s0, rng):
    # Create related initial state by adding small perturbation within valid ranges
    eps = 0.01
    s0_prime = s0.copy()
    
    # Perturb cart position (clamp to valid range)
    s0_prime[0] = np.clip(s0_prime[0] + rng.uniform(-eps, eps), -4.8, 4.8)
    
    # Perturb cart velocity (no hard bounds in observation space)
    s0_prime[1] = np.clip(s0_prime[1] + rng.uniform(-eps, eps), -np.inf, np.inf)
    
    # Perturb pole angle (clamp to valid range for CartPole)
    s0_prime[2] = np.clip(s0_prime[2] + rng.uniform(-eps, eps), -0.418, 0.418)
    
    # Perturb pole angular velocity (no hard bounds in observation space)
    s0_prime[3] = np.clip(s0_prime[3] + rng.uniform(-eps, eps), -np.inf, np.inf)
    
    return s0_prime


def score(src, fu):
    # For a deterministic policy starting from similar initial states,
    # actions at corresponding time steps should be reasonably consistent.
    # A corrupted agent may show excessive random action flipping between runs.
    
    min_len = min(src.length, fu.length)
    
    if min_len == 0:
        return float('inf')
    
    # Compute proportion of action mismatches at corresponding time steps
    action_mismatch_rate = np.sum(src.actions[:min_len] != fu.actions[:min_len]) / min_len
    
    # Return mismatch rate as violation score (higher = more violated)
    return float(action_mismatch_rate)
