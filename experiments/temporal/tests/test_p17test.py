"""Q7 post-2017 test set: candidate sqlite and the frozen playlist selection rule."""
import sqlite3

from experiments.temporal.p17test_data import build_examples, song_id_hex, write_candidates


def _t(v, artists=("A", "B"), dur=200):
    return {"video_id": v, "title": f"T{v}", "artists": list(artists), "album": {"name": "Al"}, "duration_seconds": dur}


def test_write_candidates_dedups_and_uses_primary_artist(tmp_path):
    snap = {"playlists": {"p": {"tracks": [_t("v1"), _t("v2", ("C",), None)]}, "q": {"tracks": [_t("v1")]}}}
    assert write_candidates(snap, tmp_path / "c.sqlite") == 2
    db = sqlite3.connect(tmp_path / "c.sqlite")
    assert db.execute("SELECT id, artist, duration_ms, occurrences FROM tracks ORDER BY id").fetchall() == [
        (song_id_hex("v1"), "A", 200_000, 0), (song_id_hex("v2"), "C", 0, 0)]
    assert dict(db.execute("SELECT id, song_id FROM sources"))[song_id_hex("v2")] == "v2"


def test_build_examples_applies_selection_rule():
    sel = {"min_matched": 4, "min_post2017_share": 0.5, "n_seeds": 2}
    new = {f"n{i}": (f"isrc:N{i}", 2020) for i in range(6)}
    old = {f"o{i}": (f"isrc:O{i}", 2010) for i in range(6)}
    matched = {**new, **old, "dup": ("isrc:N0", 2020)}
    pl = lambda ids, title="T": {"raw": {"title": title}, "tracks": [{"video_id": v} for v in ids]}
    snap = {"playlists": {"keep": pl(["n0", "dup", "x", "n1", "o0", "n2", "o1"], " Mix "),
                          "old": pl(["o0", "o1", "o2", "n0"]), "few": pl(["n0", "n1", "n2"])}}
    ex, counts = build_examples(snap, matched, sel)
    assert counts == {"playlists": 3, "too_few_matched": 1, "mostly_pre2018": 1, "selected": 1, "hidden_songs": 3}
    (e,) = ex
    assert e.seed_keys == ("isrc:N0", "isrc:N1") and e.hidden_keys == {"isrc:O0", "isrc:N2", "isrc:O1"}
    assert e.prompt == "Mix" and e.meta["source_example_id"] == "keep" and e.split == "p17-test"


def test_q7_helpers(tmp_path):
    import pandas as pd
    from types import SimpleNamespace
    from evaluation.examples import Example
    from experiments.temporal.p17test import analyse, era_labels, records, with_seed_rows
    store = SimpleNamespace(ids=["r0", "r1", "r2"], keys=["isrc:A", "isrc:B", "isrc:B"])
    e = Example("p17-test:p", "p17-test", "t", (), ("isrc:B", "isrc:X"),
                frozenset({"isrc:US1201000001", "isrc:US1202100001", "isrc:B"}), {"source_example_id": "p"})
    (f,) = with_seed_rows([e], store)
    assert f.seed_ids == ("r1",)                                     # first row per key; unknown seed key skipped
    pd.DataFrame({"key": ["isrc:US1202100001"], "deezer_date": ["2021-03-01"]}).to_parquet(tmp_path / "e.parquet")
    eras = era_labels(["isrc:US1201000001", "isrc:US1202100001"], tmp_path / "e.parquet")
    assert eras["isrc:US1202100001"] == {"era_isrc": "2021+", "era_deezer": "2021+"}
    assert eras["isrc:US1201000001"] == {"era_isrc": "2010-13", "era_deezer": "unknown"}
    eras |= {k: {"era_isrc": "2021+", "era_deezer": "unknown"} for k in ("isrc:B", "isrc:X")}   # seeds
    recs = records([f], {f.example_id: ["isrc:US1202100001"]}, eras, mpd_keys=set())
    assert {r["seed_era"] for r in recs} == {"post-2017"}
    assert [(r["key"], r["hit50"]) for r in recs] == [("isrc:US1201000001", 0.0), ("isrc:US1202100001", 1.0)]
    a = analyse(recs)
    assert a["isrc"]["post_minus_pre_not_in_mpd"]["diff"] == 1.0 and a["n_not_in_mpd"] == 2


def test_seed_era_is_modal_side_with_ties_unlabelled():
    from experiments.temporal.p17test import seed_era
    eras = {"a": {"era_isrc": "2021+"}, "b": {"era_isrc": "2018-20"}, "c": {"era_isrc": "<=2009"},
            "d": {"era_isrc": "unknown"}}
    assert seed_era(["a", "b", "c", "d"], eras) == "post-2017"
    assert seed_era(["a", "c"], eras) is None and seed_era(["d"], eras) is None
    import pytest
    with pytest.raises(KeyError):                                   # unlabelled seeds must not be skipped silently
        seed_era(["a", "zz"], eras)
