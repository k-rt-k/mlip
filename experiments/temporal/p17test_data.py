"""Q7 post-2017 test set: pipeline candidates and examples from a YouTube Music playlist snapshot.

Design and selection rule: `p17test.yaml` (frozen before collection). Steps, all outputs in $MLIP_DATA/post2017/testset:
  1. youtube_music/scripts/search_playlists.py --prompts-file queries.txt --limit 5 --output playlists.json
  2. python -m experiments.temporal.p17test_data candidates      -> candidates.sqlite (pipeline catalog schema)
  3. spotify/scripts/mpd_pipeline.py produce/consume --catalog candidates.sqlite (no era filter, no ISRC exclusion)
  4. spotify/scripts/post2017_collect.py --pipeline-out pipeline --out . --min-year 0  -> clap.npz, eras.parquet
  5. python -m experiments.temporal.p17test_data examples        -> examples.jsonl (+ selection.json counts)
A song's identity is its ISRC recording key (strict Deezer match); songs without one cannot be embedded and are
dropped, as are repeated recordings within a playlist (first occurrence kept).
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import yaml

from autoresearch.paths import data_path
from evaluation.examples import Example, save_examples
from evaluation.recordings import recording_key
from spotify.src.eras import isrc_year

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "experiments" / "temporal" / "p17test.yaml"
SPLIT = "p17-test"


def root() -> Path:
    return data_path("post2017", "testset")


def song_id_hex(song_id: str) -> str:
    """Pipeline ids must be alphanumeric (as post2017_candidates.song_id_hex)."""
    return song_id.encode().hex()


def write_candidates(snapshot: dict, path: Path) -> int:
    """Unique tracks of every playlist as a pipeline catalog sqlite (`tracks` + `sources`); artist = first credited
    artist, as Deezer's strict match compares the primary artist. Returns the count."""
    seen = {}
    for pl in snapshot["playlists"].values():
        for t in pl["tracks"]:
            seen.setdefault(t["video_id"], t)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("CREATE TABLE tracks (id TEXT PRIMARY KEY, artist TEXT, title TEXT, album TEXT, "
               "duration_ms INTEGER, occurrences INTEGER NOT NULL)")
    db.execute("CREATE TABLE sources (id TEXT PRIMARY KEY, song_id TEXT, source TEXT, views REAL, chart_first_date TEXT)")
    rows = [(song_id_hex(v), t["artists"][0], t["title"], (t.get("album") or {}).get("name") or "",
             int(t["duration_seconds"] or 0) * 1000) for v, t in seen.items()]
    db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?,0)", rows)
    db.executemany("INSERT INTO sources VALUES (?,?,?,NULL,NULL)", [(song_id_hex(v), v, "p17test") for v in seen])
    db.commit()
    db.close()
    tmp.replace(path)
    return len(rows)


def matched_songs(clap_npz: Path) -> dict[str, tuple[str, int | None]]:
    """{YouTube video id: (ISRC recording key, ISRC year)} of embedded songs (post2017_collect output)."""
    with np.load(clap_npz, allow_pickle=False) as d:
        return {str(v): (recording_key({"isrc": str(i)}, str(v)), isrc_year(str(i)))
                for v, i in zip(d["song_id"], d["isrc"])}


def build_examples(snapshot: dict, matched: dict, sel: dict) -> tuple[list[Example], dict]:
    """Examples of playlists passing the frozen selection rule, plus per-rule counts."""
    out, counts = [], {"playlists": len(snapshot["playlists"]), "too_few_matched": 0, "mostly_pre2018": 0,
                       "selected": 0}
    for pid in sorted(snapshot["playlists"]):
        pl = snapshot["playlists"][pid]
        keys, years = [], []
        for t in pl["tracks"]:
            m = matched.get(t["video_id"])
            if m and m[0] not in keys:
                keys.append(m[0])
                years.append(m[1])
        if len(keys) < sel["min_matched"]:
            counts["too_few_matched"] += 1
            continue
        if np.mean([y is not None and y >= 2018 for y in years]) < sel["min_post2017_share"]:
            counts["mostly_pre2018"] += 1
            continue
        seeds, hidden = keys[:sel["n_seeds"]], keys[sel["n_seeds"]:]
        title = (pl["raw"].get("title") or "").strip() or None
        out.append(Example(example_id=f"{SPLIT}:{pid}", split=SPLIT, prompt=title, seed_ids=(),
                           seed_keys=tuple(seeds), hidden_keys=frozenset(hidden),
                           meta={"source_example_id": pid, "n_seeds": sel["n_seeds"]}))
        counts["selected"] += 1
    counts["hidden_songs"] = sum(len(e.hidden_keys) for e in out)
    return out, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["candidates", "examples"])
    a = ap.parse_args(argv)
    d = root()
    snapshot = json.loads((d / "playlists.json").read_text())
    if a.step == "candidates":
        print(write_candidates(snapshot, d / "candidates.sqlite"), "candidates")
        return
    sel = yaml.safe_load(CONFIG.read_text())["selection"]
    examples, counts = build_examples(snapshot, matched_songs(d / "clap.npz"), sel)
    save_examples(examples, d / "examples.jsonl")
    (d / "selection.json").write_text(json.dumps(counts, indent=1))
    print(counts)


if __name__ == "__main__":
    main()
