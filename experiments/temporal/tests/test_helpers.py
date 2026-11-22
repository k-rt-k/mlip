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


def test_exact_interval_for_zero_cells():
    from experiments.temporal.common import exact_ci
    lo, hi = exact_ci(0, 23)
    assert lo == 0.0 and abs(hi - 0.148) < 0.002          # Clopper-Pearson 0/23
    s = boot_stat([0.0] * 40, [f"g{i % 4}" for i in range(40)], binary=True)
    assert s["ci"] == "exact" and s["hits"] == 0 and s["hi"] > 0.4   # effective n = 4 groups


def test_boot_diff_and_slope():
    from experiments.temporal.common import boot_diff, boot_slope
    d = boot_diff([1, 1, 0, 0], ["a", "b", "c", "d"], [1, 1, 0, 0], [0, 0, 1, 1])
    assert d["diff"] == 1.0 and d["lo"] <= 1.0 <= d["hi"]
    s = boot_slope([2013, 2014, 2015, 2016], [0.0, 1.0, 2.0, 3.0], ["a", "b", "c", "d"])
    assert abs(s["slope"] - 1.0) < 1e-9


def test_logit_needs_hits_in_every_era():
    from experiments.temporal.regression import logit
    recs = [{"era_isrc": e, "hit50": float(i % 3 == 0), "log_occ": float(i % 7), "group": i}
            for i, e in enumerate(["<=2009"] * 300 + ["2014-17"] * 20)]
    out = logit(recs, "era_isrc", ["<=2009", "2014-17"], {"log1p_occ": "log_occ"}, n_boot=5)
    assert "note" in out and out["era_hits"]["2014-17"] < 10


def test_worst_case_assigns_unknown_songs():
    from experiments.temporal.catalog_gap import worst_case
    recs = [{"era_isrc": "<=2009", "in_catalog": 1.0, "group": 1}, {"era_isrc": "unknown", "in_catalog": 0.0, "group": 2}]
    assert worst_case(recs, "isrc")["<=2009"]["mean"] == 0.5


def test_pop_features_shapes():
    from experiments.temporal.regression import pop_features
    x = np.arange(100, dtype=float) % 37
    assert pop_features(x, "none")[0].shape == (100, 0)
    d, names = pop_features(x, "decile")
    assert d.shape[1] == len(names) == 9 and set(np.unique(d)) <= {0.0, 1.0}
    assert pop_features(x, "spline")[0].shape[0] == 100
