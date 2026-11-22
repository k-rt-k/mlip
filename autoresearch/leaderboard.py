"""Append-only JSONL leaderboard, safe under concurrent writers."""
import fcntl
import json
from pathlib import Path

from autoresearch.paths import data_path


def _default() -> Path:
    return data_path("autoresearch", "leaderboard.jsonl")


def append(row: dict, path=None) -> None:
    p = Path(path) if path else _default()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read(path=None) -> list[dict]:
    p = Path(path) if path else _default()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
