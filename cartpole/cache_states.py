"""Cache the states the original agent visits from the training suites, with its greedy actions
(data/train_states.npz), so mutant checks don't repeat the rollouts."""

import json
import os

import numpy as np

from behaviour_check import lockstep_rollouts
from common import AGENT_DIR, DATA_DIR, SUITE_DIR, batch_greedy, load_actor, read_suite

STATES_PATH = os.path.join(DATA_DIR, "train_states.npz")


def load_states():
    if not os.path.exists(STATES_PATH):
        with open(os.path.join(SUITE_DIR, "split.json"), encoding="utf-8") as f:
            inits = np.concatenate([read_suite(i) for i in json.load(f)["train"]])
        original = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
        states, _ = lockstep_rollouts(original, inits)
        np.savez_compressed(STATES_PATH, states=states, actions=batch_greedy(original, states))
    data = np.load(STATES_PATH)
    return data["states"], data["actions"]


if __name__ == "__main__":
    s, a = load_states()
    print(s.shape, np.bincount(a))
