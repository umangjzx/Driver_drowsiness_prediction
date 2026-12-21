"""python -m drowsiness_core session.jsonl  ->  summary + coaching as JSON."""
import json
import sys

from .coach import TripCoach
from .session import load, summarize

if len(sys.argv) != 2:
    sys.exit("usage: python -m drowsiness_core <session.jsonl>")
s = summarize(load(sys.argv[1]))
print(json.dumps({"summary": s, "coach": TripCoach().advise(s)}, indent=2))
