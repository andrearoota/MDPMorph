import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AGENT_DIR, greedy_action, load_actor, make_env  # noqa: E402
from vec_env import noise_seed, simulate  # noqa: E402


def gym_episode(env, actor, init):
    env.reset(seed=0)
    env.unwrapped.state = np.array(init, dtype=np.float64)
    obs, states, actions = np.array(init, dtype=np.float32), [np.array(init, dtype=np.float32)], []
    for _ in range(500):
        a = greedy_action(actor, obs)
        obs, _, term, trunc, _ = env.step(a)
        actions.append(a)
        states.append(obs)
        if term or trunc:
            break
    return np.array(states), np.array(actions)


def test_matches_gymnasium_without_noise():
    actor = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    rng = np.random.default_rng(123)
    # random starts plus wider ones so some episodes terminate early
    inits = np.concatenate([rng.uniform(-0.05, 0.05, (150, 4)), rng.uniform(-0.2, 0.2, (50, 4))])
    batch = simulate(actor, inits)
    env = make_env()
    for i, init in enumerate(inits):
        states, actions = gym_episode(env, actor, init)
        tr = batch.trace(i)
        assert tr.length == len(actions), f"episode {i}: length {tr.length} vs gym {len(actions)}"
        assert np.array_equal(tr.actions, actions), f"episode {i}: actions differ"
        assert np.array_equal(tr.states, states), f"episode {i}: states differ"


def test_noise_streams_shared_across_agents_and_differ_by_role():
    actor = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    inits = np.zeros((2, 4))
    seeds = [noise_seed(0, 0, 0, "source"), noise_seed(0, 0, 0, "source")]
    a = simulate(actor, inits, eps=1e-3, seeds=seeds)
    assert np.array_equal(a.states[0], a.states[1])
    b = simulate(actor, inits[:1], eps=1e-3, seeds=[noise_seed(0, 0, 0, "followup")])
    assert not np.array_equal(a.states[0], b.states[0])
