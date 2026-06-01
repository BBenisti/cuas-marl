"""C-UAS environment, implementing the PettingZoo ParallelEnv contract.

Wraps the abstract KinematicEngine (the dynamics) into the RL interface:
observation/action spaces, observation construction (partial observability),
the cooperative shared reward, and termination. The engine is injected, so the
dynamics layer can later be swapped for a physics simulator without touching the
agents (see SPECIFICATION.md, section 4).

Baseline (Phases 1-4): homogeneous interceptors, discrete actions.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .kinematic_engine import KinematicEngine, InterceptorProfile, DIRECTIONS

# Action = move_idx * 2 + engage_bit. Movement and engagement are DECOUPLED:
# every action specifies both a move (0..7 = directions, 8 = stay) and whether to
# engage. This removes the pathological "move XOR engage" exclusivity.
N_MOVE = 9
STAY = 8
N_ACTIONS = N_MOVE * 2  # 18


class CUASParallelEnv(ParallelEnv):
    metadata = {"name": "cuas_parallel_v0"}

    def __init__(self, config: dict, reward: dict | None = None,
                 engine: KinematicEngine | None = None):
        self.cfg = config
        self.reward_cfg = reward or {}
        # Potential-based reward shaping (Ng, Harada & Russell, 1999): adds a dense
        # signal F = gamma * Phi(s') - Phi(s) that guides interceptors toward threats
        # without changing the optimal policy. shaping_coef = 0 disables it.
        self.shaping_coef = float(self.reward_cfg.get("shaping_coef", 0.0))
        self.shaping_gamma = float(self.reward_cfg.get("shaping_gamma", 0.99))
        self.engine = engine or KinematicEngine(config)

        self.n_def = int(config["n_defenders"])
        self.max_steps = int(config["max_steps"])
        self.k_threats = int(config["max_threats_obs"])
        self.k_allies = int(config["max_allies_obs"])
        self.arena = float(config["arena_size"])

        self.possible_agents = [f"interceptor_{i}" for i in range(self.n_def)]
        self.agents = list(self.possible_agents)
        # 'auto' (baseline): action = movement only, Discrete(9). 'explicit' (Phase 5):
        # action also carries an engage bit, Discrete(18).
        self.engagement_mode = config.get("engagement_mode", "auto")

        # Observation layout (per defender), all normalised:
        #   own:    [x, y, ammo, cooldown]                      -> 4
        #   zone:   [dx, dy] (relative to defender)             -> 2
        #   threat: [dx, dy, dvx, dvy, present] x k_threats     -> 5 * k
        #   ally:   [dx, dy, present] x k_allies                -> 3 * k
        self._obs_dim = 4 + 2 + 5 * self.k_threats + 3 * self.k_allies
        self._obs_space = spaces.Box(-1.0, 1.0, shape=(self._obs_dim,), dtype=np.float32)
        n_act = N_MOVE if self.engagement_mode == "auto" else N_ACTIONS
        self._act_space = spaces.Discrete(n_act)
        self._t = 0

    # PettingZoo requires these as methods.
    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_space

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        rng = np.random.default_rng(self.cfg.get("seed") if seed is None else seed)
        self.engine.reset(rng)
        self.agents = list(self.possible_agents)
        self._t = 0
        obs = self._observations()
        infos = {a: {} for a in self.agents}
        return obs, infos

    # ------------------------------------------------------------------- step
    def step(self, actions: dict):
        eng = self.engine
        move = np.zeros((self.n_def, 2))
        engage = np.zeros(self.n_def, dtype=bool)
        auto = self.engagement_mode == "auto"
        for i, a in enumerate(self.possible_agents):
            act = int(actions[a])
            if auto:
                move_idx = act
            else:
                move_idx, engage_bit = divmod(act, 2)
                engage[i] = bool(engage_bit)
            if move_idx != STAY:
                move[i] = DIRECTIONS[move_idx] * eng.profile.v_max

        phi_s = self._potential()
        ev = eng.step(move, None if auto else engage)
        base_reward = self._reward(ev)
        shaping = 0.0
        if self.shaping_coef:
            phi_next = self._potential()
            shaping = self.shaping_coef * (self.shaping_gamma * phi_next - phi_s)
        team_reward = base_reward + shaping
        self._t += 1

        success = eng.n_alive == 0
        truncated = self._t >= self.max_steps
        done = success or truncated

        obs = self._observations()
        rewards = {a: team_reward for a in self.agents}
        terminations = {a: success for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        infos = {a: {"shots": ev.shots, "kills": len(ev.kills_distance),
                     "leaks": ev.leaks, "threats_alive": eng.n_alive,
                     "engage_requested": (self.n_def if auto else int(engage.sum())),
                     "shaping": float(shaping), "base_reward": float(base_reward)}
                 for a in self.agents}
        if done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    # ----------------------------------------------------------------- reward
    def _reward(self, ev) -> float:
        r = self.reward_cfg
        total = 0.0
        ref = self.engine.dist_ref()
        debris_radius = float(r.get("debris_radius", 16.0))
        for dist in ev.kills_distance:
            norm = min(dist / ref, 1.0)
            total += float(r.get("kill_base", 2.0)) + float(r.get("kill_distance", 8.0)) * norm
            if dist <= debris_radius:
                total -= float(r.get("debris", 20.0))
        total -= float(r.get("leak", 100.0)) * ev.leaks
        total -= float(r.get("cost_shot", 0.1)) * ev.shots
        total -= float(r.get("cost_step", 0.0))
        return total

    def _potential(self) -> float:
        """Shaping potential Phi(s): higher when interceptors are close to threats.

        Phi = -(1/arena) * sum over alive threats of (distance to nearest defender).
        Moving a defender toward threats raises Phi -> positive shaping reward.
        Returns 0 when no threat is alive (the absorbing-state convention).
        """
        eng = self.engine
        if not eng.thr_alive.any():
            return 0.0
        tp = eng.thr_pos[eng.thr_alive]
        d = np.linalg.norm(tp[:, None, :] - eng.def_pos[None, :, :], axis=2)
        return -float(d.min(axis=1).sum()) / self.arena

    # ------------------------------------------------------------ observation
    def _observations(self) -> dict:
        eng = self.engine
        half = self.arena / 2.0
        out = {}
        alive = np.where(eng.thr_alive)[0]
        for i, agent in enumerate(self.possible_agents):
            pos = eng.def_pos[i]
            vec = [
                (pos[0] - half) / half, (pos[1] - half) / half,
                eng.def_ammo[i] / max(eng.profile.ammo, 1),
                eng.def_cooldown[i] / max(eng.profile.cooldown, 1),
                (eng.centre[0] - pos[0]) / half, (eng.centre[1] - pos[1]) / half,
            ]
            # Nearest detected threats (within detection radius).
            if alive.size:
                rel = eng.thr_pos[alive] - pos
                d = np.linalg.norm(rel, axis=1)
                seen = alive[d <= eng.profile.r_detect]
            else:
                seen = np.array([], dtype=int)
            if seen.size:
                rel = eng.thr_pos[seen] - pos
                order = np.argsort(np.linalg.norm(rel, axis=1))[: self.k_threats]
                seen = seen[order]
            for k in range(self.k_threats):
                if k < seen.size:
                    j = seen[k]
                    rel = (eng.thr_pos[j] - pos) / eng.profile.r_detect
                    vel = eng.thr_vel[j] / max(self.cfg["threat_speed_max"], 1e-6)
                    vec += [rel[0], rel[1], vel[0], vel[1], 1.0]
                else:
                    vec += [0.0, 0.0, 0.0, 0.0, 0.0]
            # Nearest allies.
            others = [k for k in range(self.n_def) if k != i]
            if others:
                rel = eng.def_pos[others] - pos
                order = np.argsort(np.linalg.norm(rel, axis=1))[: self.k_allies]
                allies = [others[o] for o in order]
            else:
                allies = []
            for k in range(self.k_allies):
                if k < len(allies):
                    rel = (eng.def_pos[allies[k]] - pos) / self.arena
                    vec += [rel[0], rel[1], 1.0]
                else:
                    vec += [0.0, 0.0, 0.0]
            out[agent] = np.clip(np.asarray(vec, dtype=np.float32), -1.0, 1.0)
        return out

    def render(self):
        from ..viz.render import render_episode_frame
        return render_episode_frame(self.engine)
