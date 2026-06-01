"""Lightweight training logger.

Collects scalar series in memory (always) and optionally mirrors them to
TensorBoard when a log directory is provided. The notebooks plot from the
in-memory series, so TensorBoard is optional.
"""

from __future__ import annotations

from collections import defaultdict


class Logger:
    def __init__(self, log_dir: str | None = None):
        self.series = defaultdict(list)
        self._writer = None
        if log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._writer = SummaryWriter(log_dir)
            except Exception:
                self._writer = None

    def log(self, step: int, **scalars):
        for k, v in scalars.items():
            if v is None:
                continue
            self.series[k].append((step, float(v)))
            if self._writer is not None:
                self._writer.add_scalar(k, float(v), step)

    def values(self, key: str):
        steps = [s for s, _ in self.series[key]]
        vals = [v for _, v in self.series[key]]
        return steps, vals
