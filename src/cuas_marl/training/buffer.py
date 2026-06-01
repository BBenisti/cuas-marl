"""Replay buffer for off-policy learning (IQL, QMIX).

Stores flat per-agent transitions. With shared parameters, all agents' transitions
are pooled into a single buffer and treated as independent samples.
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self._idx = 0
        self._full = False

    def add(self, obs, action, reward, next_obs, done):
        i = self._idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self._idx = (i + 1) % self.capacity
        self._full = self._full or self._idx == 0

    def __len__(self):
        return self.capacity if self._full else self._idx

    def sample(self, batch_size: int):
        idx = np.random.randint(0, len(self), size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )
