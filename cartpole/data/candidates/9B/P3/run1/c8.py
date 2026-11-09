import numpy as np

NAME = "policy_smoothness"


def transform(s0, rng):
    # Create a slightly perturbed initial state by adding small random noise
    return s0 + rng.uniform(-0.01, 0.01, size=s0.shape)


def score(src, fu):
    # Compare actions at the first few time steps between source and follow-up episodes
    # For a correctly trained agent with smooth policy, similar states should lead to 
    # similar actions in the early trajectory (within deterministic physics constraints)
    max_steps = min(len(src.actions), len(fu.actions))
    if max_steps == 0:
        return 0.0
    
    action_diff = np.sum(np.abs(src.actions[:max_steps] - fu.actions[:max_steps]))
    
    # Also check episode length difference as a secondary signal
    length_diff = abs(src.length - fu.length)
    
    # Combined violation score (higher = more violated)
    return action_diff + 0.5 * length_diff
