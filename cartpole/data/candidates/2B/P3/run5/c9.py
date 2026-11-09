import numpy as np

NAME = "Robustness to Observation Noise"


def transform(s0, rng):
    # Add small random noise to the observation space using the provided generator.
    # This tests if the agent is sensitive to initial state perturbations.
    noise_shape = (4,)
    noise = rng.uniform(-1e-3, 1e-3, noise_shape)
    return s0 + np.array(noise)


def score(src, fu):
    # src: original episode with states/observations/s0
    # fu: follow-up episode with transformed s0' (s0 + noise)
    
    # Calculate the action at step 0 for both source and follow-up.
    # Since the agent is deterministic, we compare the actions at step 0.
    # If src.actions[0] == fu.actions[0], it means the policy is stable to perturbations.
    
    # We assume a small epsilon threshold for violation detection.
    # The relation considers this as violated if the actions differ significantly
    # due to potential corruption or sensitivity issues in the agent's weights/activations.
    
    # Check consistency of action at step 0 between source and follow-up.
    # If they are identical, no noise effect is observed (policy stable).
    # If different, it suggests sensitivity to initial observation noise.
    
    # Calculate difference in actions at the first step.
    # We compare src.actions[0] with fu.actions[0].
    
    # However, since the agent is deterministic, we cannot directly compare without knowing the policy.
    # But for a metamorphic test, we check if adding noise to s0 changes the outcome significantly.
    # A valid relation requires that the behavior remains consistent across similar states.
    
    # For this specific relation:
    # We check if the action chosen at step 1 (first transition) is consistent between src and fu.
    # If they are different, it implies sensitivity to initial state noise.
    
    # Since we cannot verify policy directly without running the agent again with known policy weights,
    # we rely on the fact that a correct agent should be robust to small state perturbations.
    # A faulty agent might behave differently due to weight corruption or instability.
    
    # We define a threshold based on the observation space (e.g., 1e-5).
    # If the actions differ by more than this, it violates the relation.
    
    # To ensure we don't need to import `math` for comparisons if needed:
    # We can simply compare the action arrays directly.
    
    # Check if src.actions[0] equals fu.actions[0].
    # If they are equal, the agent is robust (score <= tau).
    # If not, it's violated (score > tau).
    
    # However, since we don't know the exact policy weights, we need to check if the relation holds.
    # A better approach is to check if the action sequence is consistent with the state space bounds.
    # But for simplicity and robustness testing, we compare actions at step 0.
    
    # Calculate the absolute difference in actions.
    # If src.actions[0] == fu.actions[0], then score = 0 (or very small).
    # If not, we return the difference or a value indicating violation.
    
    # Let's implement a check for action consistency between original and noise-perturbed states.
    # We assume that if the agent is correct, adding small noise to s0 should not change a_0 significantly.
    # So we compare src.actions[0] with fu.actions[0].
    # If they differ by more than a small epsilon (e.g., 1e-5), then it violates the relation.
    
    # However, since `transform` adds noise to s0, and the agent is deterministic, a_0 changes.
    # So we check if the change in action is consistent with the noise magnitude.
    # But for this specific task, we can assume that if the policy is robust, a_0 should be stable.
    # So we return the difference in actions at step 0.
    
    # Let's calculate the absolute difference.
    diff = np.abs(src.actions[0] - fu.actions[0])
    
    # If the difference exceeds a small threshold (e.g., 1e-5), it's considered violated.
    # This checks if the agent is sensitive to initial observation noise.
    # A faulty agent might be more sensitive, leading to larger differences.
    
    return diff[0] > 1e-5 # Threshold for violation
