"""Command-line IQL training for robust long runs (no notebook kernel state).

Usage (from the repo root, with the venv active):
    python scripts/train_iql.py --episodes 3000 --out runs/iql_long

Trains a shared-parameter IQL agent, saves the trained Q-network, writes the
learning curve to CSV, and prints a greedy-policy diagnostic (engagements
requested vs shots fired vs kills, plus the shaping/base-reward split) so you can
see what the policy actually learned -- without any kernel-restart pain.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cuas_marl.training.trainer import (  # noqa: E402
    train_iql, evaluate, evaluate_random, save_checkpoint)
from cuas_marl.envs.base_env import CUASParallelEnv  # noqa: E402


def greedy_diagnostic(config: dict, agent, seed: int = 99) -> dict:
    env = CUASParallelEnv(config["env"], reward=config["reward"])
    obs, _ = env.reset(seed=seed)
    tot = {"engage_requested": 0, "shots": 0, "kills": 0,
           "shaping": 0.0, "base_reward": 0.0}
    while env.agents:
        actions = {a: agent.act(obs[a], explore=False) for a in env.agents}
        obs, _, _, _, infos = env.step(actions)
        info = infos[env.possible_agents[0]]
        for k in tot:
            tot[k] += info[k]
    return tot


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(__file__)
    ap.add_argument("--config", default=os.path.join(here, "..", "configs", "default.yaml"))
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--out", default="runs/iql")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    os.makedirs(args.out, exist_ok=True)

    rand = evaluate_random(config, episodes=30)
    print(f"RANDOM : interception_rate={rand['interception_rate']:.3f}")

    ckpt = os.path.join(args.out, "iql_q.pt")
    agent, logger = train_iql(config, n_episodes=args.episodes, log_dir=args.out,
                              checkpoint_path=ckpt)
    written = save_checkpoint(agent.q.state_dict(), ckpt)
    print(f"best checkpoint saved to {written}")

    trained = evaluate(config, agent, episodes=30)
    print(f"IQL    : interception_rate={trained['interception_rate']:.3f}")

    d = greedy_diagnostic(config, agent)
    print("--- greedy-policy diagnostic (one episode) ---")
    print(f"engage_requested : {d['engage_requested']}")
    print(f"shots fired      : {d['shots']}")
    print(f"kills            : {d['kills']}")
    print(f"shaping reward   : {d['shaping']:.1f}")
    print(f"base reward      : {d['base_reward']:.1f}")

    eps, ir = logger.values("interception_rate")
    np.savetxt(os.path.join(args.out, "interception_rate.csv"),
               np.column_stack([eps, ir]), delimiter=",",
               header="episode,interception_rate", comments="")
    print(f"saved model + curve to {args.out}/")


if __name__ == "__main__":
    main()
