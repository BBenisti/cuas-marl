"""Config-driven training and evaluation for the C-UAS environment.

Entry points called from the notebooks:
    from cuas_marl.training.trainer import train_iql, evaluate, evaluate_random
"""

from __future__ import annotations

import numpy as np

from ..envs.base_env import CUASParallelEnv
from ..agents.iql import IQLAgent
from ..eval.metrics import summarise_episode, aggregate
from .logger import Logger


def _make_env(config: dict) -> CUASParallelEnv:
    return CUASParallelEnv(config["env"], reward=config["reward"])


def save_checkpoint(state_dict, path: str) -> str:
    """Save a state_dict robustly across torch builds.

    Tries the default save, then the legacy (non-zipfile) format that avoids the
    crc32/zipfile code path some Windows torch builds choke on, then a numpy .npz
    fallback. Returns the path actually written.
    """
    import torch
    try:
        torch.save(state_dict, path)
        return path
    except Exception:
        try:
            torch.save(state_dict, path, _use_new_zipfile_serialization=False)
            return path
        except Exception:
            np_path = path + ".npz"
            np.savez(np_path, **{k: v.cpu().numpy() for k, v in state_dict.items()})
            return np_path


def train_iql(config: dict, n_episodes: int | None = None, log_dir: str | None = None,
              scenario_seed: int | None = None, eval_every: int = 50, eval_episodes: int = 10,
              checkpoint_path: str | None = None, verbose: bool = True):
    """Train a shared-parameter IQL agent. Returns (agent, logger).

    If `scenario_seed` is set, every episode uses that same scenario (useful as a
    code-correctness check: the agent should be able to overfit one configuration).
    Otherwise scenarios vary across training (the generalisation setting).

    The agent is periodically evaluated greedily and the BEST weights are kept --
    DQN training is unstable, so the final weights are usually not the best. The
    returned agent carries the best checkpoint.
    """
    import copy
    env = _make_env(config)
    icfg = dict(config.get("iql", {}))
    icfg.setdefault("gamma", config["training"].get("gamma", 0.99))
    icfg.setdefault("lr", config["training"].get("lr", 5e-4))
    n_episodes = int(n_episodes if n_episodes is not None else icfg.get("n_episodes", 400))

    obs_dim = env._obs_dim
    n_actions = env.action_space(env.possible_agents[0]).n
    agent = IQLAgent(obs_dim, n_actions, icfg)
    logger = Logger(log_dir)
    n_att = int(config["env"]["n_attackers"])

    best_score, best_state = -1e9, copy.deepcopy(agent.q.state_dict())
    global_step = 0
    for ep in range(n_episodes):
        reset_seed = scenario_seed if scenario_seed is not None else 10_000 + ep
        obs, _ = env.reset(seed=reset_seed)
        history, last_loss = [], None
        while env.agents:
            actions = {a: agent.act(obs[a], explore=True) for a in env.agents}
            next_obs, rewards, terms, truncs, infos = env.step(actions)
            for a in env.possible_agents:
                done = terms[a] or truncs[a]
                agent.store(obs[a], actions[a], rewards[a], next_obs[a], done)
            loss = agent.update()
            last_loss = loss if loss is not None else last_loss
            history.append({"reward": next(iter(rewards.values())),
                            **infos[env.possible_agents[0]]})
            obs = next_obs
            global_step += 1
        m = summarise_episode(history, n_att)
        logger.log(ep, ep_reward=m["reward"], interception_rate=m["interception_rate"],
                   leak_rate=m["leak_rate"], loss=last_loss, epsilon=agent.epsilon)
        if (ep + 1) % eval_every == 0:
            score = evaluate(config, agent, episodes=eval_episodes)["interception_rate"]
            logger.log(ep, eval_interception_rate=score)
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(agent.q.state_dict())
                if checkpoint_path:  # persist best weights DURING training
                    save_checkpoint(best_state, checkpoint_path)
            if verbose:
                print(f"  ep {ep+1:5d}/{n_episodes}  eval_interception={score:.3f}  "
                      f"best={best_score:.3f}  epsilon={agent.epsilon:.2f}", flush=True)

    agent.q.load_state_dict(best_state)
    agent.target.load_state_dict(best_state)
    return agent, logger


def _run_episode(env, policy, seed: int):
    obs, _ = env.reset(seed=seed)
    history = []
    while env.agents:
        actions = {a: policy(a, obs[a]) for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        history.append({"reward": next(iter(rewards.values())),
                        **infos[env.possible_agents[0]]})
    return history


def evaluate(config: dict, agent, episodes: int = 30, seed: int = 50_000) -> dict:
    """Greedy evaluation of a trained agent over several fixed scenarios."""
    env = _make_env(config)
    n_att = int(config["env"]["n_attackers"])
    rows = [summarise_episode(
        _run_episode(env, lambda a, o: agent.act(o, explore=False), seed + i), n_att)
        for i in range(episodes)]
    return aggregate(rows)


def evaluate_random(config: dict, episodes: int = 30, seed: int = 50_000) -> dict:
    env = _make_env(config)
    n_att = int(config["env"]["n_attackers"])
    rng = np.random.default_rng(0)
    rows = [summarise_episode(
        _run_episode(env, lambda a, o: int(rng.integers(env.action_space(a).n)), seed + i),
        n_att) for i in range(episodes)]
    return aggregate(rows)
