"""YTM test adapter tests on tiny fake files and a tiny catalog."""
import json
import sqlite3

import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore
from evaluation.examples import for_mode, load_examples, save_examples
from evaluation.ytm_test import build_ytm_examples, reachability_summary
from evaluation_app.retrieval_service import build_lookup

ROWS = [("a1", "Alpha", "Ann", 100, "USAAA0000001"), ("b2", "Beta", "Bob", 200, None),
        ("c3", "Gamma", "Cy", 300, "USAAA0000003"), ("e5", "Echo", "Eve", 100, "USAAA0000005")]


def trk(vid, title, artist, dur=100):
    return {"video_id": vid, "title": title, "artists": [artist], "duration_seconds": dur}


@pytest.fixture
def store():
    ids = [r[0] for r in ROWS]
    keys = [f"isrc:{r[4]}" if r[4] else f"mpd:{r[0]}" for r in ROWS]
    return CatalogStore(ids, np.eye(4, 12, dtype="float32"), keys, np.zeros(4, "int64"),
                        [r[2] for r in ROWS], {i: n for n, i in enumerate(ids)})


@pytest.fixture
def files(tmp_path):
    src = tmp_path / "s.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE tracks (id TEXT, title TEXT, artist TEXT, duration INTEGER, isrc TEXT)")
    con.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)", ROWS)
    con.commit(); con.close()
    lookup = tmp_path / "lookup.sqlite"
    build_lookup(src, lookup)
    deezer = {
        "v1": {"status": "matched", "isrc": "USAAA0000001"},   # deezer isrc wins
        "v4": {"status": "matched", "isrc": "USAAA0000003"},   # beats title match to "Beta"
        "v6": {"status": "no_match", "isrc": "USAAA0000005"},  # ignored (not matched)
    }
    ex = {"example_id": 7, "source_example_id": 3, "seed_count": 5,
          "seed_tracks": [trk("v1", "x", "y"), trk("v2", "Beta", "Bob", 201), trk("v3", "Nope", "Nobody")],
          "held_out_tracks": [trk("v4", "Beta", "Bob", 200), trk("v5", "Zed", "Zoe"),
                              trk("v6", "Echo", "Eve")]}
    ds = {"examples": [ex]}
    prompts = {"examples": [{"example_id": 7, "source_example_id": 3, "seed_count": 5,
                             "prompt": "calm music"}]}
    refs = {"prompts": [{"prompt_id": 1, "prompt": "calm music", "playlists": [],
                         "song_support": {"v4": {"track": trk("v4", "Beta", "Bob")},
                                          "v2": {"track": trk("v2", "Beta", "Bob", 201)},
                                          "v5": {"track": trk("v5", "Zed", "Zoe")}}}]}
    paths = {}
    for name, obj in [("dataset", ds), ("prompts", prompts), ("references", refs), ("deezer_map", deezer)]:
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(obj))
    paths["lookup"] = lookup
    return paths


def test_key_precedence_and_seed_ids(store, files):
    ex = {e.example_id: e for e in build_ytm_examples(store, **files)}["ytm:7"]
    # v1: deezer isrc; v2: title match -> mpd:b2; v3: unknown -> yt:v3
    assert ex.seed_keys == ("isrc:USAAA0000001", "mpd:b2", "yt:v3")
    assert ex.seed_ids == ("a1", "b2")
    # v4: deezer isrc beats title match; v5: yt:; v6: unmatched deezer -> title match isrc:...5
    assert ex.hidden_keys == {"isrc:USAAA0000003", "yt:v5", "isrc:USAAA0000005"}
    assert ex.prompt == "calm music" and ex.split == "ytm-test"


def test_meta_reachable(store, files):
    ex = {e.example_id: e for e in build_ytm_examples(store, **files)}["ytm:7"]
    assert ex.meta["reachable"] == 2          # yt:v5 is not in the catalog
    assert ex.meta["n_seeds"] == 5 and ex.meta["source_example_id"] == 3
    assert ex.meta["video_ids"] == {"seeds": ["v1", "v2", "v3"], "hidden": ["v4", "v5", "v6"]}


def test_prompt_only_hidden_is_union_of_pool(store, files):
    ex = {e.example_id: e for e in build_ytm_examples(store, **files)}["ytm-prompt:1"]
    assert ex.prompt == "calm music" and ex.seed_ids == () and ex.seed_keys == ()
    assert ex.hidden_keys == {"isrc:USAAA0000003", "mpd:b2", "yt:v5"}
    assert ex.meta["reachable"] == 2 and ex.meta["n_seeds"] == 0


def test_for_mode_and_roundtrip(store, files, tmp_path):
    exs = build_ytm_examples(store, **files)
    assert [e.example_id for e in for_mode(exs, "prompt")] == ["ytm:7", "ytm-prompt:1"]
    assert [e.example_id for e in for_mode(exs, "seeds")] == ["ytm:7"]
    assert [e.example_id for e in for_mode(exs, "both")] == ["ytm:7"]
    save_examples(exs, tmp_path / "o.jsonl")
    assert load_examples(tmp_path / "o.jsonl") == exs


def test_reachability_summary(store, files):
    s = reachability_summary(build_ytm_examples(store, **files))
    assert "seeds=5" in s and "prompts" in s and "2/3" in s
