"""Record detector samples to JSONL and summarise a drive."""
from __future__ import annotations

import json
import os
import time
from collections import Counter

import numpy as np

from . import signals as S


class SessionRecorder:
    """Append-only JSONL log: one line per sample. Cheap enough to call every frame."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fh = open(path, "a", buffering=1, encoding="utf-8")
        self._t0 = time.time()
        self.path = path

    def add(self, ear: float, mar: float, state: str = "Alert", confidence: float = 0.0, t: float | None = None) -> None:
        self._fh.write(json.dumps({"t": round((time.time() if t is None else t) - self._t0, 3), "ear": round(float(ear), 4),
                                   "mar": round(float(mar), 4), "state": state, "conf": round(float(confidence), 3)}) + "\n")

    def close(self) -> None:
        self._fh.close()


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarize(samples: list[dict], ear_threshold: float | None = None, mar_threshold: float = 0.65) -> dict:
    """Deterministic drive summary. All thresholds are reported so the result can be audited."""
    samples = sorted((s for s in samples if s.get("ear") is not None and s.get("t") is not None), key=lambda s: s["t"])
    if len(samples) < 2:
        return {"valid": False, "reason": "not enough samples"}
    ts = [s["t"] for s in samples]
    ears = [s["ear"] for s in samples]
    mars = [s.get("mar", 0.0) for s in samples]
    thr = ear_threshold if ear_threshold is not None else S.calibrate_ear_threshold(ears)
    duration = ts[-1] - ts[0]

    cl = S.closures(ts, ears, thr)
    blinks = [c for c in cl if c.duration < S.LONG_CLOSURE_S]
    long_ = [c for c in cl if c.duration >= S.LONG_CLOSURE_S]
    severe = [c for c in cl if c.duration >= S.SEVERE_CLOSURE_S]
    yw = S.yawns(ts, mars, mar_threshold)
    pmax = S.max_perclos(ts, ears, thr)
    plast = S.perclos(ts, ears, thr)

    # per-minute timeline of closure fraction, for trend
    minutes = int(duration // 60) + 1
    timeline = []
    for m in range(minutes):
        lo, hi = ts[0] + 60 * m, ts[0] + 60 * (m + 1)
        idx = [i for i, t in enumerate(ts) if lo <= t < hi]
        if len(idx) >= 2:
            timeline.append(round(S.perclos([ts[i] for i in idx], [ears[i] for i in idx], thr, 60, ts[idx[-1]]), 3))
    first, second = timeline[: len(timeline) // 2], timeline[len(timeline) // 2:]
    trend = "unknown"
    if len(timeline) >= 4:
        a, b = float(np.mean(first)), float(np.mean(second))
        trend = "worsening" if b > a + 0.03 else "improving" if b < a - 0.03 else "steady"

    states = Counter(s.get("state", "Alert") for s in samples)
    score = 0.0
    score += min(40.0, pmax / 0.30 * 40.0)               # PERCLOS: 30% closed time maxes out this component
    score += min(30.0, 10.0 * len(long_) + 15.0 * len(severe))
    score += min(15.0, 5.0 * len(yw))
    score += 10.0 if trend == "worsening" else 0.0
    score += min(5.0, 5.0 * states.get("Drowsy", 0) / max(len(samples), 1) * 5)
    score = float(min(100.0, score))
    level = "high" if score >= 60 or severe else "elevated" if score >= 30 else "low"

    return {
        "valid": True, "duration_s": round(duration, 1), "samples": len(samples),
        "thresholds": {"ear": round(thr, 3), "mar": mar_threshold, "long_closure_s": S.LONG_CLOSURE_S,
                       "severe_closure_s": S.SEVERE_CLOSURE_S, "perclos_warning": 0.15},
        "blinks": len(blinks), "blink_rate_per_min": round(len(blinks) / max(duration / 60, 1e-9), 1),
        "long_closures": len(long_), "severe_closures": len(severe),
        "longest_closure_s": round(max((c.duration for c in cl), default=0.0), 2),
        "yawns": len(yw), "perclos_max": round(pmax, 3), "perclos_last_min": round(plast, 3),
        "trend": trend, "timeline_perclos": timeline, "states": dict(states),
        "fatigue_score": round(score, 1), "level": level,
        "events": [{"type": "severe_closure" if c.duration >= S.SEVERE_CLOSURE_S else "long_closure",
                    "at_s": round(c.start - ts[0], 1), "duration_s": round(c.duration, 2)} for c in long_][:20],
    }
