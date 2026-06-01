"""Abstract 2D kinematic engine for the C-UAS environment (Phase 1).

Owns the world state -- civilian zone, mobile interceptors, scripted threats --
and all dynamics: motion, engagement geometry, interception rolls, leak detection.
Deliberately separate from the PettingZoo interface (base_env.py) so it can later
be swapped for a physics engine (e.g. gym-pybullet-drones) without touching the
agent code. All quantities are in normalised arena units, not kilometres
(see SPECIFICATION.md, section 13).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# 8 movement directions as unit vectors (index 0..7).
_ANGLES = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1)  # (8, 2)


@dataclass
class InterceptorProfile:
    """Capabilities of one interceptor type.

    The homogeneous baseline uses a single profile shared by all defenders.
    Phase 5 mixes several profiles (the layered defense in depth).
    """

    v_max: float = 0.6
    r_detect: float = 28.0
    r_engage: float = 9.0
    cooldown: int = 5
    ammo: int = 1000
    p_hit: float = 0.9


@dataclass
class StepEvents:
    """What happened during one engine step, consumed by the reward function."""

    shots: int = 0
    kills_distance: tuple = ()   # interception distance from zone centre, per kill
    leaks: int = 0


class KinematicEngine:
    def __init__(self, config: dict, profile: InterceptorProfile | None = None):
        self.cfg = config
        self.arena = float(config["arena_size"])
        self.centre = np.array([self.arena / 2.0, self.arena / 2.0])
        self.zone_radius = float(config["zone_radius"])
        self.n_def = int(config["n_defenders"])
        self.n_att = int(config["n_attackers"])

        ic = config["interceptor"]
        self.profile = profile or InterceptorProfile(
            v_max=float(ic["v_max"]), r_detect=float(ic["r_detect"]),
            r_engage=float(ic["r_engage"]), cooldown=int(ic["cooldown"]),
            ammo=int(ic["ammo"]), p_hit=float(ic["p_hit"]),
        )
        # Reference length used to normalise interception distance into [0, 1].
        self._dist_ref = 0.7 * self.arena
        # Baseline 'auto': defenders auto-engage the nearest in-range threat each step
        # (positioning is the only decision). 'explicit': engagement is a chosen action
        # (Phase 5, where it becomes the WTA contribution).
        self.engagement_mode = config.get("engagement_mode", "auto")

        self.rng = np.random.default_rng()
        self.def_pos = np.zeros((self.n_def, 2))
        self.def_cooldown = np.zeros(self.n_def, dtype=int)
        self.def_ammo = np.zeros(self.n_def, dtype=int)
        self.thr_pos = np.zeros((self.n_att, 2))
        self.thr_vel = np.zeros((self.n_att, 2))
        self.thr_alive = np.zeros(self.n_att, dtype=bool)

    # ------------------------------------------------------------------ reset
    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        p = self.profile

        # Defenders: dispersed on a ring around the civilian zone, with jitter.
        init_r = float(self.cfg["defender_init_radius"])
        angles = rng.uniform(0.0, 2.0 * np.pi, size=self.n_def)
        radii = init_r + rng.uniform(-5.0, 5.0, size=self.n_def)
        self.def_pos = self.centre + np.stack(
            [np.cos(angles), np.sin(angles)], axis=1
        ) * radii[:, None]
        self.def_pos = np.clip(self.def_pos, 0.0, self.arena)
        self.def_cooldown = np.zeros(self.n_def, dtype=int)
        self.def_ammo = np.full(self.n_def, p.ammo, dtype=int)

        # Threats: spawn on a circle near the boundary, heading for a random point
        # inside the civilian zone, at a random speed.
        spawn_r = float(self.cfg["spawn_radius_frac"]) * self.arena
        sa = rng.uniform(0.0, 2.0 * np.pi, size=self.n_att)
        self.thr_pos = self.centre + np.stack(
            [np.cos(sa), np.sin(sa)], axis=1
        ) * spawn_r
        self.thr_pos = np.clip(self.thr_pos, 0.0, self.arena)
        ta = rng.uniform(0.0, 2.0 * np.pi, size=self.n_att)
        tr = rng.uniform(0.0, self.zone_radius, size=self.n_att)
        targets = self.centre + np.stack([np.cos(ta), np.sin(ta)], axis=1) * tr[:, None]
        speed = rng.uniform(
            float(self.cfg["threat_speed_min"]),
            float(self.cfg["threat_speed_max"]),
            size=self.n_att,
        )
        heading = targets - self.thr_pos
        heading /= np.linalg.norm(heading, axis=1, keepdims=True) + 1e-9
        self.thr_vel = heading * speed[:, None]
        self.thr_alive = np.ones(self.n_att, dtype=bool)

    # ------------------------------------------------------------------- step
    def step(self, move_vectors: np.ndarray, engage_flags: np.ndarray | None = None) -> StepEvents:
        """Advance one step. `move_vectors` is (N, 2). In 'explicit' mode `engage_flags`
        (N,) bool selects who engages; in 'auto' mode every defender auto-engages."""
        ev = StepEvents()
        kills_d: list = []

        # 1) Movement applies every step.
        self.def_pos += move_vectors
        self.def_pos = np.clip(self.def_pos, 0.0, self.arena)

        # 2) Engagements: who attempts to engage this step?
        p = self.profile
        if self.engagement_mode == "auto":
            engaging = range(self.n_def)
        else:
            engaging = np.where(engage_flags)[0] if engage_flags is not None else []
        for i in engaging:
            if self.def_cooldown[i] > 0 or self.def_ammo[i] <= 0:
                continue
            alive = np.where(self.thr_alive)[0]
            if alive.size == 0:
                continue
            d = np.linalg.norm(self.thr_pos[alive] - self.def_pos[i], axis=1)
            in_range = alive[d <= p.r_engage]
            if in_range.size == 0:
                continue
            # A fired shot: pick the nearest in-range threat.
            j = in_range[np.argmin(np.linalg.norm(self.thr_pos[in_range] - self.def_pos[i], axis=1))]
            ev.shots += 1
            self.def_ammo[i] -= 1
            self.def_cooldown[i] = p.cooldown
            if self.rng.random() <= p.p_hit:
                self.thr_alive[j] = False
                dist = float(np.linalg.norm(self.thr_pos[j] - self.centre))
                kills_d.append(dist)

        # 3) Threats advance.
        self.thr_pos[self.thr_alive] += self.thr_vel[self.thr_alive]

        # 4) Leak check (reached the civilian area).
        if self.thr_alive.any():
            dz = np.linalg.norm(self.thr_pos - self.centre, axis=1)
            leaked = self.thr_alive & (dz <= self.zone_radius)
            ev.leaks = int(leaked.sum())
            self.thr_alive[leaked] = False

        # 5) Cooldowns.
        self.def_cooldown = np.maximum(0, self.def_cooldown - 1)

        ev.kills_distance = tuple(kills_d)
        return ev

    # --------------------------------------------------------------- helpers
    @property
    def n_alive(self) -> int:
        return int(self.thr_alive.sum())

    def dist_ref(self) -> float:
        return self._dist_ref
