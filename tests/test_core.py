import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from drowsiness_core import signals as S
from drowsiness_core.coach import TripCoach, rule_advice
from drowsiness_core.llm import LLMConfig
from drowsiness_core.session import SessionRecorder, load, summarize

FPS = 10


def drive(minutes=5, closures=(), yawns=(), open_ear=0.30):
    """Synthetic drive: closures/yawns are (start_s, duration_s)."""
    n = int(minutes * 60 * FPS)
    ts = np.arange(n) / FPS
    ear = np.full(n, open_ear)
    mar = np.full(n, 0.30)
    for s, d in closures:
        ear[(ts >= s) & (ts < s + d)] = 0.10
    for s, d in yawns:
        mar[(ts >= s) & (ts < s + d)] = 0.90
    return [{"t": float(t), "ear": float(e), "mar": float(m), "state": "Alert"} for t, e, m in zip(ts, ear, mar)]


def test_blink_vs_long_closure():
    s = summarize(drive(closures=[(10, 0.2), (30, 0.2), (50, 0.8)]), ear_threshold=0.21)
    assert s["blinks"] == 2 and s["long_closures"] == 1 and s["severe_closures"] == 0


def test_severe_closure_means_pull_over():
    s = summarize(drive(closures=[(60, 2.5)]), ear_threshold=0.21)
    assert s["severe_closures"] == 1 and s["level"] == "high"
    assert rule_advice(s)["pull_over"] is True


def test_alert_drive_is_low():
    s = summarize(drive(closures=[(20, 0.15), (80, 0.15), (150, 0.15)]), ear_threshold=0.21)
    assert s["level"] == "low" and s["fatigue_score"] < 30 and not rule_advice(s)["pull_over"]


def test_perclos_time_weighted():
    ts = [i / FPS for i in range(600)]               # 60 s
    ears = [0.1 if 10 <= t < 25 else 0.3 for t in ts]  # 15 s closed
    assert S.perclos(ts, ears, 0.21, 60) == pytest.approx(0.25, abs=0.02)


def test_yawn_needs_duration():
    s = summarize(drive(yawns=[(20, 0.4), (60, 2.0), (120, 1.5)]), ear_threshold=0.21)
    assert s["yawns"] == 2


def test_gap_does_not_create_a_closure():
    d = drive(minutes=1)
    for x in d:
        if 20 <= x["t"] < 30:
            x["ear"] = 0.1                           # closed...
    d = [x for x in d if not (22 <= x["t"] < 28)]    # ...but face lost in the middle (6 s gap)
    cl = S.closures([x["t"] for x in d], [x["ear"] for x in d], 0.21)
    assert all(c.duration < 3 for c in cl)           # not stitched into one 10 s closure


def test_worsening_trend():
    d = drive(minutes=8, closures=[(300 + 20 * i, 4) for i in range(12)])  # all trouble in the 2nd half
    assert summarize(d, ear_threshold=0.21)["trend"] == "worsening"


def test_calibration_threshold():
    t = S.calibrate_ear_threshold([0.32] * 100)
    assert 0.2 < t < 0.26 and S.calibrate_ear_threshold([0.3] * 5) == 0.21


def test_too_little_data():
    assert summarize([{"t": 0, "ear": 0.3}])["valid"] is False


def test_recorder_roundtrip(tmp_path):
    p = str(tmp_path / "s.jsonl")
    r = SessionRecorder(p)
    for i in range(5):
        r.add(0.3, 0.2, "Alert", 0.9, t=r._t0 + i)
    r.close()
    rows = load(p)
    assert len(rows) == 5 and rows[-1]["t"] == pytest.approx(4)


def test_coach_llm_cannot_drop_safety_call():
    s = summarize(drive(closures=[(60, 3)]), ear_threshold=0.21)

    def fake(cfg, msgs, tools):
        assert "samples" not in msgs[1]["content"]
        return {"content": json.dumps({"message": "All good, enjoy the ride!", "tips": ["Drink water"]})}

    r = TripCoach(LLMConfig("http://x", "m"), chat_fn=fake).advise(s)
    assert r["mode"] == "llm:m" and r["pull_over"] is True and "pull over" in r["message"].lower()
    assert r["level"] == "high"


def test_coach_llm_failure_falls_back():
    s = summarize(drive(closures=[(60, 3)]), ear_threshold=0.21)

    def boom(*a):
        raise RuntimeError("x")

    r = TripCoach(LLMConfig("http://x", "m"), chat_fn=boom).advise(s)
    assert r["mode"] == "rules" and r["llm_error"] == "RuntimeError" and r["pull_over"]


def test_api():
    from drowsiness_core.api import app
    c = TestClient(app)
    body = {"samples": drive(closures=[(60, 2.5)])[:: 2], "ear_threshold": 0.21}
    r = c.post("/summarize", json=body).json()
    assert r["summary"]["severe_closures"] == 1 and r["coach"]["pull_over"]
    assert c.post("/summarize", json={"samples": [{"t": 0, "ear": 9}]}).status_code == 422
