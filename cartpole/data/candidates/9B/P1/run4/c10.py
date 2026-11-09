import numpy as np

NAME = "determinism_check"


def transform(s0, rng):
    # Identity transform: running from the same initial state twice
    # should produce identical episodes for a deterministic agent.
    return s0.copy()


def score(src, fu):
    # Measure violation of determinism by comparing action sequences.
    # For a correctly trained deterministic agent, actions are identical, so score = 0.
    # Any corruption that introduces stochastic behavior will cause non-zero differences.
    action_diff = np.sum(np.abs(src.actions - fu.actions))
    return float(action_diff)
