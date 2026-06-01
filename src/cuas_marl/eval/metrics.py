"""C-UAS evaluation metrics.

Aggregates per-episode outcomes into the headline numbers used to compare
algorithms: interception rate, leakage, reward.
"""

from __future__ import annotations

import numpy as np


def summarise_episode(history: list[dict], n_attackers: int) -> dict:
    kills = sum(h["kills"] for h in history)
    leaks = sum(h["leaks"] for h in history)
    reward = sum(h["reward"] for h in history)
    return {
        "interception_rate": kills / max(n_attackers, 1),
        "leak_rate": leaks / max(n_attackers, 1),
        "kills": kills,
        "leaks": leaks,
        "reward": reward,
        "length": len(history),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
