"""Pure helpers of the distractor analysis (full+pool vs full+pool+post2017)."""
import pandas as pd

from evaluation.examples import Example
from experiments.temporal.distractors import composition, intrusion, song_outcomes

MAPS = {"isrc": {"a": "<=2009", "b": "2021+"}, "deezer": {"a": "2010-13"}}


def _ex(eid, hidden, seeds=(), src="s1"):
    return Example(eid, "ytm-test", "p", (), tuple(seeds), frozenset(hidden),
                   {"source_example_id": src, "n_seeds": len(seeds)})


def test_song_outcomes_displaced_and_reachable():
    ex = [_ex("ytm:1", {"a", "b", "z"})]
    recs = {r["key"]: r for r in song_outcomes(ex, {"ytm:1": ["a", "b"]}, {"ytm:1": ["a", "d1"]}, MAPS, {"a", "b"})}
    assert (recs["a"]["displaced"], recs["b"]["displaced"]) == (0.0, 1.0)   # b pushed out by the distractor
    assert recs["z"]["displaced"] is None and recs["z"]["reach_hit_pool"] is None
    assert (recs["b"]["reach_hit_pool"], recs["b"]["reach_hit_p17"]) == (1.0, 0.0)


def test_intrusion_splits_by_post2017_answer():
    ex = [_ex("ytm:1", {"b"}, src="s1"), _ex("ytm:2", {"a"}, src="s2")]
    preds = {"ytm:1": ["d1", "d2", "a", "x"], "ytm:2": ["d1", "x", "y", "z"]}
    out = intrusion(ex, preds, {"d1", "d2"}, MAPS)
    assert out["with_post2017_answer"]["mean"] == 0.5 and out["without"]["mean"] == 0.25


def test_composition_counts_catalog_rows_by_era():
    eras = pd.DataFrame({"era_isrc": ["<=2009", "2018-20"], "era_deezer": [None, "2018-20"]},
                        index=["k1", "p1"])
    c = composition(["k1", "k2"], {"p1"}, eras)
    assert c["isrc"]["<=2009"] == {"full": 1, "post2017": 0}
    assert c["isrc"]["2018-20"] == {"full": 0, "post2017": 1}
    assert c["deezer"]["unknown"] == {"full": 2, "post2017": 0}
