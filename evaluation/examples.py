"""Common evaluation example type shared by the MPD and YouTube Music harnesses."""
import hashlib
import hmac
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


METHOD_META = ("n_seeds", "seed_video_ids")  # meta a method may see (no pid/source id: they pair siblings)


def opaque_id(example_id: str, key) -> str:
    """Deterministic id that hides the pid and n_seeds in `example_id`. `key` (str/bytes) is held by
    the harness, never given to a method, so the id cannot be inverted by hashing candidates."""
    key = key.encode() if isinstance(key, str) else key
    return "x" + hmac.new(key, example_id.encode(), hashlib.sha256).hexdigest()[:16]


def mask_inputs(ex: Example, mode) -> Example:
    """Copy of `ex` carrying only the inputs `mode` allows; the scorer keeps the original.

    Always removed: hidden_keys and any meta outside METHOD_META (labels such as
    meta["video_ids"]["hidden"], "reachable", and MPD meta["title"], which equals the prompt).
    seeds mode: prompt=None. prompt mode: seed_ids=(), seed_keys=() and no seed_video_ids;
    seed keys map to catalog rows and so count as seed inputs. Methods need not exclude
    seeds: the scorer drops seed keys before taking the top 50, so return k_out + n_seeds rows.
    both mode: every input kept. `split` is blanked so a method cannot tell held-out splits apart.
    """
    allow_text, allow_seeds = {"prompt": (True, False), "seeds": (False, True), "both": (True, True)}[mode]
    meta = {k: v for k, v in ex.meta.items() if k in METHOD_META and (allow_seeds or k != "seed_video_ids")}
    return Example(ex.example_id, "", ex.prompt if allow_text else None,
                   ex.seed_ids if allow_seeds else (), ex.seed_keys if allow_seeds else (),
                   frozenset(), meta)
