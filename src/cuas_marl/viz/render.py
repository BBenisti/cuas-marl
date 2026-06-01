"""Episode rendering (matplotlib) for the C-UAS environment.

Draws the civilian zone, the mobile interceptors with their detection and
engagement footprints, and the alive threats. Used by notebook 01 to visualise a
random policy and to calibrate the environment parameters.
"""

from __future__ import annotations

import numpy as np


def render_episode_frame(engine, ax=None, show_footprints: bool = True):
    """Render the current engine state. Returns the matplotlib Axes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.clear()
    arena = engine.arena
    ax.set_xlim(0, arena)
    ax.set_ylim(0, arena)
    ax.set_aspect("equal")
    ax.set_title("C-UAS -- random policy")

    # Civilian zone.
    ax.add_patch(Circle(engine.centre, engine.zone_radius, color="tab:green",
                        alpha=0.25, label="civilian area"))

    # Interceptors and their footprints.
    p = engine.profile
    for pos in engine.def_pos:
        if show_footprints:
            ax.add_patch(Circle(pos, p.r_detect, fill=False, ls=":",
                                ec="tab:blue", alpha=0.4))
            ax.add_patch(Circle(pos, p.r_engage, fill=False, ls="-",
                                ec="tab:blue", alpha=0.7))
    ax.scatter(engine.def_pos[:, 0], engine.def_pos[:, 1], c="tab:blue",
               marker="^", s=80, zorder=3, label="interceptor")

    # Alive threats.
    alive = engine.thr_alive
    if alive.any():
        ax.scatter(engine.thr_pos[alive, 0], engine.thr_pos[alive, 1],
                   c="tab:red", marker="x", s=40, zorder=3, label="threat")

    ax.legend(loc="upper right", fontsize=8)
    return ax


def play_random_episode(env, seed: int = 0, max_frames: int | None = None):
    """Run one episode with a random policy; return per-step metric dicts.

    Useful for parameter calibration: inspect interception/leak counts to judge
    whether the dynamics 'breathe' (neither trivial nor impossible).
    """
    obs, _ = env.reset(seed=seed)
    history = []
    step = 0
    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        any_agent = next(iter(infos))
        info = infos[any_agent]
        history.append({"step": step, "reward": next(iter(rewards.values())),
                        **info})
        step += 1
        if max_frames is not None and step >= max_frames:
            break
    return history
