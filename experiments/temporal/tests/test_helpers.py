"""Pure helpers of the temporal study: bootstrap stats, song sets, intervention outcomes, title counts."""
import numpy as np

from evaluation.examples import Example
from experiments.temporal.catalog_gap import song_sets
from experiments.temporal.common import boot_stat, by_era, load_split
from experiments.temporal.intervention import song_outcomes
from experiments.temporal.word_usage import title_frequency

MAPS = {"isrc": {"a": "<=2009", "b": "2021+"}, "deezer": {"a": "2010-13"}}


def _ex(eid, hidden, seeds=(), src="s1"):
    return Example(eid, "ytm-test", "p", (), tuple(seeds), frozenset(hidden),
                   {"source_example_id": src, "n_seeds": len(seeds)})


def test_boot_stat_mean_and_median():
    s = boot_stat([0, 1, 1, 0], ["g1", "g1", "g2", "g2"])
    assert s["mean"] == 0.5 and s["n_groups"] == 2 and s["lo"] <= 0.5 <= s["hi"]
    m = boot_stat([1, 2, 30], ["a", "b", "c"], np.median)
    assert m["mean"] == 2 and m["lo"] >= 1 and m["hi"] <= 30


def test_song_sets_dedupe_and_eras():
    ex = [_ex("ytm:1", {"a", "b"}, seeds=["c"]), _ex("ytm:2", {"a", "x"}, seeds=["c", "b"]),
          Example("ytm-prompt:p", "ytm-test", "p", (), (), frozenset({"a"}), {})]
    sets = song_sets(ex, MAPS, present={"a"})
    hidden = {(r["group"], r["key"]): r for r in sets["hidden"]}
    assert set(hidden) == {("src:s1", "a"), ("src:s1", "b"), ("src:s1", "x")}
    assert hidden[("src:s1", "a")]["in_catalog"] == 1.0 and hidden[("src:s1", "b")]["era_isrc"] == "2021+"
    assert hidden[("src:s1", "b")]["era_deezer"] == "unknown"
    assert [r["key"] for r in sets["reference"]] == ["a"]
    assert {r["key"] for r in sets["all_songs"]} == {"a", "b", "c", "x"}
    assert by_era(sets["hidden"], "in_catalog", "isrc")["<=2009"]["mean"] == 1.0


def test_song_outcomes_recovered_and_remaining():
    ex = [_ex("ytm:1", {"a", "b", "z"})]
    recs = {r["key"]: r for r in song_outcomes(ex, {"ytm:1": ["a"]}, {"ytm:1": ["a", "b"]}, MAPS,
                                               full_keys={"a"}, pool_keys={"a", "b"})}
    assert recs["a"]["recovered"] is None and recs["a"]["remaining_loss"] == 0.0
    assert recs["b"]["recovered"] == 1.0 and recs["b"]["remaining_loss"] == 0.0
    assert recs["z"]["recovered"] == 0.0 and recs["z"]["remaining_loss"] is None


def test_title_frequency_substring_vs_token():
    out = title_frequency(["emo rap", "rage"], ["Emo Rap!!", "garage", "RAGE beats"], [1262304000, 1483228800, 0])
    assert out["emo rap"]["substring"] == 1 and out["emo rap"]["years"] == {2010: 1}
    assert out["rage"]["substring"] == 2 and out["rage"]["token"] == 1


def test_mpd_test_refused():
    import pytest
    with pytest.raises(PermissionError):
        load_split("mpd-test")
