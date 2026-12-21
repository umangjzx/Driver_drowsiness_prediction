"""Trip coach: turns a session summary into advice. Rules decide; an optional LLM only words the message.

Safety: the fatigue level and the "pull over" flag come from rules in code. The LLM sees only the numeric summary
(never raw logs), cannot change the level, and any failure falls back to the rule-based text.
"""
from __future__ import annotations

import json
from typing import Callable

from .llm import LLMConfig, chat as http_chat

SYSTEM = ("You are a calm driver-safety coach. Given a JSON fatigue summary, reply with ONLY JSON "
          '{"message": str, "tips": [str]} : 2-3 sentences plus up to 4 practical tips. Do not contradict the level or '
          "the pull_over flag, do not give medical diagnoses, and keep it non-alarming but clear.")


def rule_advice(s: dict) -> dict:
    if not s.get("valid"):
        return {"level": "unknown", "pull_over": False, "message": "Not enough data to assess this drive.", "tips": []}
    level, tips = s["level"], []
    pull = bool(s["severe_closures"]) or level == "high"
    if s["severe_closures"]:
        tips.append(f"{s['severe_closures']} eye closure(s) lasted over {s['thresholds']['severe_closure_s']:.0f}s: treat as microsleep and stop.")
    if s["perclos_max"] >= 0.15:
        tips.append(f"Eyes were closed {s['perclos_max']:.0%} of the time in the worst minute (warning level is 15%).")
    if s["yawns"] >= 2:
        tips.append(f"{s['yawns']} yawns detected: a sign of rising sleepiness.")
    if s["trend"] == "worsening":
        tips.append("Fatigue was getting worse as the drive went on.")
    if level != "low":
        tips += ["Take a 15-20 minute break in a safe place; a short nap works better than coffee alone.",
                 "Avoid starting long drives during your usual sleep window (roughly 2-6 am and early afternoon)."]
    else:
        tips.append("No sustained fatigue signs. Keep taking a break every ~2 hours.")
    msg = {"high": "High fatigue risk. Pull over safely and rest before driving on.",
           "elevated": "Elevated fatigue. Plan a break soon.",
           "low": "Drive looked alert."}[level]
    return {"level": level, "pull_over": pull, "message": msg, "tips": tips[:6]}


class TripCoach:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def advise(self, summary: dict) -> dict:
        base = rule_advice(summary)
        base["mode"] = "rules"
        if not self.llm or not summary.get("valid"):
            return base
        brief = {k: summary[k] for k in ("duration_s", "blinks", "blink_rate_per_min", "long_closures", "severe_closures",
                                         "longest_closure_s", "yawns", "perclos_max", "trend", "fatigue_score", "level")}
        brief["pull_over"] = base["pull_over"]
        try:
            msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": json.dumps(brief)}], None)
            raw = (msg.get("content") or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            data = json.loads(raw)
            text = str(data["message"]).strip()[:600]
            tips = [str(t)[:200] for t in data.get("tips", [])][:4]
            if base["pull_over"] and "pull" not in text.lower() and "stop" not in text.lower():
                text += " " + base["message"]  # never let the wording drop the safety call
            base.update({"message": text, "tips": tips or base["tips"], "mode": f"llm:{self.llm.model}"})
        except Exception as exc:
            base["llm_error"] = type(exc).__name__
        return base
