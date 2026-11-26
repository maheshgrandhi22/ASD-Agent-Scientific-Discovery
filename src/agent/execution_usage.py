"""Per-run metadata-only accounting. No prompts, responses or credentials are stored."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import time
import uuid
import warnings

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "gemini_usage"
# Standard paid tier, checked 2026-11-26: https://ai.google.dev/gemini-api/docs/pricing
RATES = {"gemini-3.5-flash-lite": (0.30, 2.50)}
_session = ContextVar("asd_usage_session", default=None)
_role = ContextVar("asd_usage_role", default=None)
FIELDS = ("total_input_tokens", "total_output_tokens", "total_thought_tokens",
          "total_cached_tokens", "total_tool_use_tokens", "total_tokens")


def usage_record(model, data):
    raw = data.get("usage") if isinstance(data, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    counts = {k: raw[k] if type(raw.get(k)) is int and raw[k] >= 0 else None for k in FIELDS}
    i, o, t = (counts[k] for k in FIELDS[:3])
    rate = RATES.get(model)
    # Do not guess omitted thought counts or unpriced tools. Ignore cache discounts.
    estimate = None
    if rate and all(x is not None for x in (i, o, t)) and counts['total_tool_use_tokens'] in (None, 0):
        estimate = round((i * rate[0] + (o + t) * rate[1]) / 1_000_000, 10)
    return {**counts, "estimated_usd": estimate,
            "pricing_basis": "standard paid tier, uncached, 2026-11-26" if rate else None,
            "input_usd_per_million": rate[0] if rate else None,
            "output_usd_per_million": rate[1] if rate else None}


def _emit(event):
    scope = _session.get()
    if scope is None:
        return
    sid, directory = scope
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / (sid + ".jsonl")).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                                "session_id": sid, **event}, allow_nan=False) + "\n")
    except OSError:
        # Observability must not change experimental output.
        warnings.warn("Unable to persist Gemini usage metadata.", RuntimeWarning)


@contextmanager
def usage_session(directory=None):
    sid = uuid.uuid4().hex
    token = _session.set((sid, Path(directory) if directory is not None else DEFAULT_DIR))
    role_token = _role.set(None)
    start = time.perf_counter()
    _emit({"kind": "session_start"})
    status = "exception"
    try:
        yield sid
        status = "returned"
    finally:
        try:
            _emit({"kind": "session_end", "status": status,
                   "duration_seconds": round(time.perf_counter() - start, 6)})
        finally:
            _role.reset(role_token)
            _session.reset(token)


def tracked_stage(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if _session.get() is None:
                return fn(*args, **kwargs)
            token = _role.set(name)
            start = time.perf_counter()
            status = "exception"
            try:
                result = fn(*args, **kwargs)
                status = "returned"
                return result
            finally:
                try:
                    _emit({"kind": "stage", "role": name, "status": status,
                           "duration_seconds": round(time.perf_counter() - start, 6)})
                finally:
                    _role.reset(token)
        return wrapped
    return decorate


def record_api_call(model, operation, data, duration_seconds, status):
    if _session.get() is not None:
        _emit({"kind": "api_call", "role": _role.get() or ("Multimodal analysis" if operation == "image" else "Unattributed Gemini text"),
               "model": model, "operation": operation, "status": status,
               "duration_seconds": round(duration_seconds, 6), **usage_record(model, data)})


def load_session(sid, directory=None):
    if not isinstance(sid, str) or len(sid) != 32 or any(c not in '0123456789abcdef' for c in sid):
        raise ValueError("Invalid usage session ID")
    p = (Path(directory) if directory is not None else DEFAULT_DIR) / (sid + ".jsonl")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(events):
    calls = [e for e in events if e.get("kind") == "api_call"]
    known = [e["estimated_usd"] for e in calls if e.get("estimated_usd") is not None]
    ends = [e for e in events if e.get("kind") == "session_end"]
    groups = {}
    for e in calls:
        g = groups.setdefault(e["role"], {"role": e["role"], "api_calls": 0, "api_seconds": 0.0, "costed_calls": 0, "known_estimated_usd": None})
        g["api_calls"] += 1
        g["api_seconds"] = round(g["api_seconds"] + e["duration_seconds"], 6)
        if e.get("estimated_usd") is not None:
            g["costed_calls"] += 1
            g["known_estimated_usd"] = round((g["known_estimated_usd"] or 0) + e["estimated_usd"], 10)
    return {"api_calls": len(calls), "failed_api_calls": sum(e.get("status") != "success" for e in calls),
            "reported_tokens": {k: sum(e[k] for e in calls if e.get(k) is not None) if any(e.get(k) is not None for e in calls) else None for k in FIELDS},
            "calls_with_reported_tokens": {k: sum(e.get(k) is not None for e in calls) for k in FIELDS},
            "known_estimated_usd": round(sum(known), 10) if known else None,
            "costed_calls": len(known), "unpriced_calls": len(calls) - len(known),
            "session_seconds": ends[-1]["duration_seconds"] if ends else None,
            "roles": list(groups.values()), "stage_timings": [e for e in events if e.get("kind") == "stage"]}
