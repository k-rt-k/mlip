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


def test_normalised_catalog_isrc_still_matches(tmp_path):
    rows = [("h1", "Hyph", "Hal", 100, "us-aaa-0000009"), ("m1", "Mal", "Max", 100, "BADISRC"),
            ("l1", "Low", "Lou", 100, "usaaa0000008")]
    src = tmp_path / "s.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE tracks (id TEXT, title TEXT, artist TEXT, duration INTEGER, isrc TEXT)")
    con.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)", rows)
    con.commit(); con.close()
    lookup = tmp_path / "l.sqlite"
    build_lookup(src, lookup)
    store = CatalogStore(["h1", "m1", "l1"], np.eye(3, 12, dtype="float32"),
                         ["isrc:USAAA0000009", "mpd:m1", "isrc:USAAA0000008"], np.zeros(3, "int64"),
                         ["Hal", "Max", "Lou"], {"h1": 0, "m1": 1, "l1": 2})
    t = lambda v, ti, a: {"video_id": v, "title": ti, "artists": [a], "duration_seconds": 100}
    ds = {"examples": [{"example_id": 1, "source_example_id": 1, "seed_count": 5,
                        "seed_tracks": [t("a", "Hyph", "Hal"), t("b", "Mal", "Max")],
                        "held_out_tracks": [t("c", "Low", "Lou"), t("d", "Mal", "Max")]}]}
    pr = {"examples": [{"source_example_id": 1, "prompt": "p"}]}
    paths = {}
    for n, o in [("ds", ds), ("pr", pr), ("rf", {"prompts": []}), ("dz", {})]:
        paths[n] = tmp_path / f"{n}.json"
        paths[n].write_text(json.dumps(o))
    ex, = build_ytm_examples(store, dataset=paths["ds"], prompts=paths["pr"], references=paths["rf"],
                             deezer_map=paths["dz"], lookup=lookup)
    assert ex.seed_ids == ("h1", "m1")
    assert ex.seed_keys == ("isrc:USAAA0000009", "mpd:m1")
    assert ex.hidden_keys == {"isrc:USAAA0000008", "mpd:m1"} and ex.meta["reachable"] == 2
    assert ex.meta["seed_video_ids"] == ["a", "b"]


def test_summary_counts_direct_vectors(store, files):
    exs = build_ytm_examples(store, **files)
    assert "any seed vector 1/1" in reachability_summary(exs)


def test_for_mode_accepts_seed_video_ids_without_catalog_rows():
    from evaluation.examples import Example
    mk = lambda meta: Example("x", "ytm-test", "p", (), ("yt:v",), frozenset(), meta)
    assert for_mode([mk({"seed_video_ids": ["v"]})], "both")
    assert for_mode([mk({"seed_video_ids": ["v"]})], "seeds")
    assert not for_mode([mk({})], "seeds")
