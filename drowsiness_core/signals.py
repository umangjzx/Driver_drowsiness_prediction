"""Eye-closure and yawn metrics from a time series of (t, EAR, MAR) samples.

Definitions (documented so results can be checked):
  closure   : consecutive samples with EAR < ear_threshold
  blink     : closure shorter than LONG_CLOSURE_S (and at least MIN_CLOSURE_S, to ignore single-frame noise)
  long closure : >= LONG_CLOSURE_S seconds    (fatigue-related, microsleep-like)
  severe closure: >= SEVERE_CLOSURE_S seconds  (dangerous while driving)
  PERCLOS   : fraction of time eyes are closed in a window (classic fatigue measure; > ~0.15 over 1 min is a warning level)
  yawn      : MAR above mar_threshold for at least YAWN_MIN_S seconds
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_CLOSURE_S = 0.05
LONG_CLOSURE_S = 0.5
SEVERE_CLOSURE_S = 2.0
YAWN_MIN_S = 1.0
GAP_S = 1.0  # a gap in samples longer than this (face lost / paused) ends the current run


@dataclass
class Run:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def calibrate_ear_threshold(ears, default: float = 0.21) -> float:
    """Per-driver threshold: 75% of their typical open-eye EAR (90th percentile), clamped to a sane range."""
    ears = np.asarray([e for e in ears if e is not None and e > 0], dtype=float)
    if len(ears) < 30:
        return default
    return float(np.clip(0.75 * np.percentile(ears, 90), 0.12, 0.30))


def _runs(ts, flags) -> list[Run]:
    """Consecutive True runs, split at sampling gaps. A run's end is the last True sample plus half an interval."""
    out: list[Run] = []
    start = last = None
    for i, (t, f) in enumerate(zip(ts, flags)):
        if f and start is not None and t - last > GAP_S:
            out.append(Run(start, last))
            start = last = None
        if f:
            if start is None:
                start = t
            last = t
        elif start is not None:
            out.append(Run(start, t))  # closes at the first open sample
            start = last = None
    if start is not None:
        out.append(Run(start, last))
    return out


def closures(ts, ears, ear_threshold: float) -> list[Run]:
    ts, ears = np.asarray(ts, float), np.asarray(ears, float)
    flags = ears < ear_threshold
    return [r for r in _runs(ts, flags) if r.duration >= MIN_CLOSURE_S]


def yawns(ts, mars, mar_threshold: float) -> list[Run]:
    ts, mars = np.asarray(ts, float), np.asarray(mars, float)
    return [r for r in _runs(ts, mars > mar_threshold) if r.duration >= YAWN_MIN_S]


def perclos(ts, ears, ear_threshold: float, window_s: float = 60.0, end: float | None = None) -> float:
    """Fraction of the last `window_s` seconds the eyes were closed (time-weighted)."""
    ts, ears = np.asarray(ts, float), np.asarray(ears, float)
    if len(ts) < 2:
        return 0.0
    end = ts[-1] if end is None else end
    m = ts >= end - window_s
    t, e = ts[m], ears[m] < ear_threshold
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    dt = np.where(dt > GAP_S, 0.0, dt)          # ignore gaps
    total = dt.sum()
    return float((dt * e[:-1]).sum() / total) if total > 0 else 0.0


def max_perclos(ts, ears, ear_threshold: float, window_s: float = 60.0, step_s: float = 10.0) -> float:
    ts = np.asarray(ts, float)
    if len(ts) < 2:
        return 0.0
    ends = np.arange(ts[0] + min(window_s, ts[-1] - ts[0]), ts[-1] + 1e-9, step_s)
    return max((perclos(ts, ears, ear_threshold, window_s, e) for e in ends), default=0.0)
