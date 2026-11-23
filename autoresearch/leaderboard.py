"""Append-only JSONL leaderboard and test-touch log, safe under concurrent writers."""
import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path

from autoresearch.paths import data_path


def _default() -> Path:
    return data_path("autoresearch", "leaderboard.jsonl")


def _touches_default() -> Path:
    return data_path("autoresearch", "test_touches.jsonl")


def _append(row: dict, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _read(p: Path) -> list[dict]:
    """Complete lines only: a trailing line without newline is a write in progress and is skipped."""
    if not p.exists():
        return []
    with open(p) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            text = f.read()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    lines = text.split("\n")[:-1]   # last element is "" or a partial line
    return [json.loads(line) for line in lines if line.strip()]


def append(row: dict, path=None) -> None:
    _append(row, Path(path) if path else _default())


def read(path=None) -> list[dict]:
    return _read(Path(path) if path else _default())


def log_test_touch(event: dict, path=None) -> None:
    """Record a held-out split access BEFORE the method runs, so crashed runs still count."""
    _append({"event": "test_touch", "time": datetime.now(timezone.utc).isoformat(), **event},
            Path(path) if path else _touches_default())


def read_test_touches(path=None) -> list[dict]:
    return _read(Path(path) if path else _touches_default())
