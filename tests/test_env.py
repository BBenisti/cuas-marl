"""Environment tests (Phase 1)."""

import os
import numpy as np
import pytest
import yaml

from cuas_marl.envs.base_env import CUASParallelEnv, N_ACTIONS

CFG = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")


def make_env():
    cfg = yaml.safe_load(open(CFG))
    return CUASParallelEnv(cfg["env"], reward=cfg["reward"]), cfg


def test_reset_shapes():
    env, cfg = make_env()
    obs, infos = env.reset(seed=0)
    assert set(obs) == set(env.possible_agents)
    for a in env.agents:
        assert obs[a].shape == (env._obs_dim,)
        assert obs[a].min() >= -1.0 and obs[a].max() <= 1.0


def test_step_contract():
    env, _ = make_env()
    env.reset(seed=0)
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
    for d in (obs, rewards, terms, truncs, infos):
        assert set(d) == set(env.possible_agents)
    # Cooperative: all agents share the same reward.
    assert len(set(rewards.values())) == 1


def test_random_episode_terminates():
    env, cfg = make_env()
    env.reset(seed=1)
    steps = 0
    while env.agents:
        env.step({a: env.action_space(a).sample() for a in env.agents})
        steps += 1
        assert steps <= cfg["env"]["max_steps"] + 1
    assert env.engine.n_alive == 0 or steps >= cfg["env"]["max_steps"]


def test_detection_exceeds_engagement():
    env, _ = make_env()
    assert env.engine.profile.r_detect > env.engine.profile.r_engage
