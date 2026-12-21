"""FastAPI: POST /summarize (samples -> summary + coaching), GET /health."""
from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .coach import TripCoach
from .session import summarize

app = FastAPI(title="Drowsiness Trip Coach", version="2.0.0")
coach = TripCoach()


class Sample(BaseModel):
    t: float
    ear: float = Field(ge=0, le=1)
    mar: float = Field(default=0.0, ge=0, le=5)
    state: str = "Alert"


class Req(BaseModel):
    samples: list[Sample] = Field(max_length=200_000)
    ear_threshold: float | None = Field(default=None, ge=0.05, le=0.5)
    advice: bool = True


@app.get("/health")
def health():
    return {"status": "ok", "llm": coach.llm.model if coach.llm else None}


@app.post("/summarize")
def summarize_ep(req: Req):
    s = summarize([x.model_dump() for x in req.samples], req.ear_threshold)
    return {"summary": s, "coach": coach.advise(s) if req.advice else None}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("drowsiness_core.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
