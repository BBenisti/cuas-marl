"""Independent Q-Learning agent (Phase 2 -- naive baseline).

Each interceptor acts on its own local observation with NO coordination and NO
centralised value: this is the learned floor that QMIX (Phase 3) must beat.
Parameters are SHARED across the homogeneous interceptors, so the only difference
with QMIX will be the coordination mechanism (a mixing network), not the network
capacity -- this isolates the variable of interest in the comparison.

Standard DQN ingredients: epsilon-greedy exploration, a target network, and a
Huber TD loss. (Double DQN is an easy later upgrade.)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .networks import QNetwork
from ..training.buffer import ReplayBuffer


class IQLAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict):
        self.n_actions = n_actions
        self.gamma = float(cfg.get("gamma", 0.99))
        self.batch_size = int(cfg.get("batch_size", 128))
        self.learning_starts = int(cfg.get("learning_starts", 1000))
        self.target_update = int(cfg.get("target_update_freq", 500))
        self.eps_start = float(cfg.get("epsilon_start", 1.0))
        self.eps_end = float(cfg.get("epsilon_end", 0.05))
        self.eps_decay = int(cfg.get("epsilon_decay_steps", 20000))
        # Reward scaling: pure numerical conditioning for DQN stability. A positive
        # scale leaves the optimal policy unchanged (argmax is scale-invariant).
        self.reward_scale = float(cfg.get("reward_scale", 1.0))

        self.q = QNetwork(obs_dim, n_actions, int(cfg.get("hidden", 128)))
        self.target = QNetwork(obs_dim, n_actions, int(cfg.get("hidden", 128)))
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=float(cfg.get("lr", 5e-4)))
        self.buffer = ReplayBuffer(int(cfg.get("buffer_size", 100_000)), obs_dim)
        self._steps = 0
        self._updates = 0

    @property
    def epsilon(self) -> float:
        frac = min(self._steps / max(self.eps_decay, 1), 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore:
            self._steps += 1
            if np.random.random() < self.epsilon:
                return int(np.random.randint(self.n_actions))
        with torch.no_grad():
            q = self.q(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
        return int(torch.argmax(q).item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.add(obs, action, reward * self.reward_scale, next_obs, done)

    def update(self) -> float | None:
        if len(self.buffer) < max(self.learning_starts, self.batch_size):
            return None
        obs, act, rew, next_obs, done = self.buffer.sample(self.batch_size)
        q = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Double DQN: the online net picks the next action, the target net
            # evaluates it. Decoupling selection from evaluation curbs the
            # overestimation bias that drives the "learn then collapse" pattern.
            next_a = self.q(next_obs).argmax(dim=1, keepdim=True)
            target_q = self.target(next_obs).gather(1, next_a).squeeze(1)
            y = rew + self.gamma * (1.0 - done) * target_q
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self._updates += 1
        if self._updates % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())
