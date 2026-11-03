"""Train the original SACD CartPole agent with the cares_reinforcement_learning library.

Same loop as gymnasium_envrionments/scripts/train_loops/policy_loop.py::policy_based_train
(random exploration, then train every `number_steps_per_train_policy` steps), but with a
plain deterministic evaluation, because the evaluation hook in that file was rewritten for MR testing.
"""

import argparse
import logging
import os
import shutil

import numpy as np

from common import AGENT_DIR, DATA_DIR, greedy_action, make_agent, make_env
from cares_reinforcement_learning.memory import MemoryBuffer
from cares_reinforcement_learning.util import helpers as hlp
from cares_reinforcement_learning.util.configurations import SACDConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def evaluate(agent, episodes: int, seed: int) -> list[float]:
    env = make_env()
    returns = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done, ret = False, 0.0
        while not done:
            state, reward, terminated, truncated, _ = env.step(greedy_action(agent.actor_net, state))
            ret += reward
            done = terminated or truncated
        returns.append(ret)
    agent.actor_net.train()
    return returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=150_000)
    parser.add_argument("--exploration_steps", type=int, default=5_000)
    parser.add_argument("--eval_every", type=int, default=5_000)
    args = parser.parse_args()

    config = SACDConfig(max_steps_training=args.max_steps, max_steps_exploration=args.exploration_steps)
    hlp.set_seed(args.seed)
    agent = make_agent(config)
    memory = MemoryBuffer(max_capacity=config.buffer_size)
    env = make_env()
    env.action_space.seed(args.seed)
    state, _ = env.reset(seed=args.seed)

    ckpt_dir = os.path.join(DATA_DIR, "training", f"seed{args.seed}")
    best_mean, best_step, episode_reward = -1.0, None, 0.0
    for step in range(config.max_steps_training):
        if step < config.max_steps_exploration:
            action = env.action_space.sample()
        else:
            action = int(agent.select_action_from_policy(state))
        next_state, reward, terminated, truncated, _ = env.step(action)
        memory.add(state, action, reward, next_state, terminated)
        state = next_state
        episode_reward += reward

        if step >= config.max_steps_exploration and step % config.number_steps_per_train_policy == 0:
            agent.train_policy(memory, config.batch_size)

        if terminated or truncated:
            state, _ = env.reset()
            episode_reward = 0.0

        if (step + 1) % args.eval_every == 0:
            returns = evaluate(agent, 20, seed=10_000)
            mean = float(np.mean(returns))
            logging.info(f"step {step + 1}: eval mean {mean:.1f} min {min(returns):.0f}")
            agent.save_models(os.path.join(ckpt_dir, f"step_{step + 1}"), "SACD")
            if mean > best_mean:
                best_mean, best_step = mean, step + 1
            if min(returns) == 500 and evaluate(agent, 100, seed=20_000).count(500.0) >= 95:
                best_mean, best_step = 500.0, step + 1
                logging.info("acceptance reached (>=95/100 episodes at 500), stopping")
                break

    src = os.path.join(ckpt_dir, f"step_{best_step}")
    os.makedirs(AGENT_DIR, exist_ok=True)
    for f in ("SACD_actor.pht", "SACD_critic.pht"):
        shutil.copy(os.path.join(src, f), os.path.join(AGENT_DIR, f))
    logging.info(f"original agent = checkpoint step {best_step} (eval mean {best_mean:.1f})")


if __name__ == "__main__":
    main()
