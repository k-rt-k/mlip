"""Common evaluation example type shared by the MPD and YouTube Music harnesses."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    example_id: str              # "mpd-dev:<pid>:<n_seeds>" | "ytm:<id>" | "ytm-prompt:<id>"
    split: str                   # "mpd-dev" | "mpd-test" | "ytm-test"
    prompt: str | None           # None when no text request exists
    seed_ids: tuple[str, ...]    # catalog row IDs of seeds found in the catalog
    seed_keys: tuple[str, ...]   # recording keys of ALL seeds (for exclusion)
    hidden_keys: frozenset[str]  # recording keys of hidden/relevant songs
    meta: dict


def _to_json(e: Example) -> str:
    d = {"example_id": e.example_id, "split": e.split, "prompt": e.prompt,
         "seed_ids": list(e.seed_ids), "seed_keys": list(e.seed_keys),
         "hidden_keys": sorted(e.hidden_keys), "meta": e.meta}
    return json.dumps(d, sort_keys=True)


def save_examples(examples, path) -> str:
    """Write JSON lines; return the file's sha256 (the "split hash")."""
    data = "".join(_to_json(e) + "\n" for e in examples).encode()
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_examples(path) -> list[Example]:
    out = []
    for line in Path(path).read_text().splitlines():
        d = json.loads(line)
        out.append(Example(d["example_id"], d["split"], d["prompt"], tuple(d["seed_ids"]),
                           tuple(d["seed_keys"]), frozenset(d["hidden_keys"]), d["meta"]))
    return out


def for_mode(examples, mode) -> list[Example]:
    """Filter to examples usable in "prompt", "seeds" or "both" input mode.

    Seeds count if there are catalog rows (seed_ids) or seed video IDs (meta["seed_video_ids"],
    whose direct CLAP vectors need no catalog row)."""
    need = {"prompt": (True, False), "seeds": (False, True), "both": (True, True)}[mode]
    return [e for e in examples
            if (not need[0] or e.prompt is not None) and (not need[1] or e.seed_ids or e.meta.get("seed_video_ids"))]
