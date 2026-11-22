"""Scorer, guardrail, grouping and bootstrap tests on a hand-built 6-row store."""
import math

import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.scoring import GUARDRAILS, aggregate, group_of, paired_delta, ranked_keys, score_example

KEYS = ["k0", "k1", "k1", "k3", "k4", "k5"]           # rows 1 and 2 share a recording
OCC = [100, 5, 5, 20, 1, 50]
ARTISTS = ["A", "B", "B", "C", "A", "D"]


@pytest.fixture
def store():
    ids = [f"r{i}" for i in range(6)]
    return CatalogStore(ids, np.eye(6, 8, dtype="float32"), list(KEYS), np.array(OCC, "int64"),
                        list(ARTISTS), {i: n for n, i in enumerate(ids)})


def ex(eid="e", seeds=("k0",), hidden=("k3", "k5", "kX"), meta=None):
    return Example(eid, "mpd-dev", "p", (), tuple(seeds), frozenset(hidden), meta or {})


def test_ranked_keys_drop_seeds_collapse_duplicates_skip_padding(store):
    assert ranked_keys([0, 1, 2, 3, -1, 4, 5], store, ex()) == ["k1", "k3", "k4", "k5"]
    assert ranked_keys([0, 1, 2, 3, 4, 5], store, ex(), k=2) == ["k1", "k3"]


def test_score_example_exact_metrics(store):
    m = score_example([0, 1, 2, 3, 4, 5, -1], store, ex())
    # deduped list: k1, k3(hit), k4, k5(hit); 3 relevant
    assert m["precision@5"] == pytest.approx(2 / 5)
    assert m["hit_rate@5"] == 1.0
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg@5"] == pytest.approx(dcg / idcg)
    assert m["recall@50"] == pytest.approx(2 / 3)


def test_score_example_guardrails(store):
    m = score_example([0, 1, 2, 3, 4, 5], store, ex())
    # top-5 after dedupe: rows 1, 3, 4, 5 -> occurrences 5, 20, 1, 50; artists B, C, A, D
    assert m["pop_median@5"] == pytest.approx(12.5)
    assert m["pop_p10@5"] == pytest.approx(np.percentile([5, 20, 1, 50], 10))
    assert m["obscure_share@5"] == pytest.approx(2 / 4)
    assert m["artist_unique@5"] == pytest.approx(4 / 4)   # over the 4 returned items
    assert set(m) == {"precision@5", "hit_rate@5", "ndcg@5", "recall@50", "pop_median@5",
                      "pop_p10@5", "obscure_share@5", "artist_unique@5"}


def test_score_example_artist_unique_over_returned_items(store):
    m = score_example([1, 4], store, ex())        # artists B, A over 2 returned items
    assert m["artist_unique@5"] == 1.0 and m["obscure_share@5"] == 1.0


def test_score_example_empty_and_seed_only_lists(store):
    for rows in ([], [0, -1]):
        m = score_example(rows, store, ex())
        assert m["precision@5"] == 0 and m["recall@50"] == 0
        assert all(m[g] is None for g in GUARDRAILS)


def test_hidden_seed_overlap_is_not_relevant(store):
    # k0 is both a seed and hidden: it can never be predicted, so recall's denominator excludes it
    m = score_example([3, 5], store, ex(seeds=("k0",), hidden=("k0", "k3", "k5")))
    assert m["recall@50"] == pytest.approx(1.0) and m["ndcg@5"] == pytest.approx(1.0)


def test_group_of_ytm_mpd_prompt_only():
    assert group_of(ex("ytm:3", meta={"source_example_id": 7, "n_seeds": 5})) == "src:7"
    assert group_of(ex("mpd-dev:9:5", meta={"pid": 9, "n_seeds": 5})) == "pid:9"
    assert group_of(ex("ytm-prompt:2", meta={"source_example_id": None, "n_seeds": 0})) == "ex:ytm-prompt:2"


def _per_example(n=30, seed=1):
    rng = np.random.default_rng(seed)
    return {f"e{i}": {"n_seeds": 5 if i % 2 else 20, "group": f"g{i // 2}",
                      "precision@5": float(rng.random()), "recall@50": float(rng.random())}
            for i in range(n)}


def test_aggregate_deterministic_and_ci_contains_mean():
    pe = _per_example()
    a = aggregate(pe, n_boot=500, seed=3, group_key="group")
    assert a == aggregate(pe, n_boot=500, seed=3, group_key="group")
    assert set(a) == {"overall", "n_seeds=5", "n_seeds=20"}
    for part in a.values():
        assert set(part) == {"precision@5", "recall@50", "guardrail_n"}
        for k, s in part.items():
            if k != "guardrail_n":
                assert s["lo"] <= s["mean"] <= s["hi"]
    vals = [r["precision@5"] for r in pe.values()]
    assert a["overall"]["precision@5"]["mean"] == pytest.approx(np.mean(vals))
    assert a["n_seeds=5"]["precision@5"]["mean"] == pytest.approx(
        np.mean([r["precision@5"] for r in pe.values() if r["n_seeds"] == 5]))
    assert aggregate(pe, n_boot=500, seed=4, group_key="group") != a


def test_aggregate_resamples_whole_groups():
    # Two groups whose members are identical within a group: group resampling yields only
    # means from {0, 0.5, 1}; example-level resampling would produce other values.
    pe = {f"e{i}": {"n_seeds": 5, "group": "a" if i < 4 else "b", "m": 0.0 if i < 4 else 1.0}
          for i in range(8)}
    a = aggregate(pe, n_boot=200, seed=0, group_key="group")["overall"]["m"]
    assert a["lo"] in (0.0, 0.5, 1.0) and a["hi"] in (0.0, 0.5, 1.0)


def test_paired_delta_identical_is_zero_and_signed():
    pe = _per_example()
    assert paired_delta(pe, pe, "precision@5", n_boot=200, group_key="group") == \
        {"delta": 0.0, "lo": 0.0, "hi": 0.0}
    better = {k: {**v, "precision@5": v["precision@5"] + 0.1} for k, v in pe.items()}
    d = paired_delta(better, pe, "precision@5", n_boot=200, group_key="group")
    assert d["delta"] == pytest.approx(0.1) and d["lo"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        paired_delta(pe, {"e0": pe["e0"]}, "precision@5")


def test_aggregate_skips_undefined_guardrails():
    pe = {f"e{i}": {"n_seeds": 5, "group": f"g{i}", "precision@5": 0.0,
                    "artist_unique@5": None if i < 2 else 0.5 + 0.1 * i} for i in range(6)}
    a = aggregate(pe, n_boot=300, seed=0, group_key="group")["overall"]
    assert a["guardrail_n"] == 4
    assert a["artist_unique@5"]["mean"] == pytest.approx(np.mean([0.7, 0.8, 0.9, 1.0]))
    assert 0.7 <= a["artist_unique@5"]["lo"] <= a["artist_unique@5"]["hi"] <= 1.0
    assert a["precision@5"]["mean"] == 0.0
    none = {k: {**v, "artist_unique@5": None} for k, v in pe.items()}
    b = aggregate(none, n_boot=50, group_key="group")["overall"]
    assert b["guardrail_n"] == 0 and b["artist_unique@5"] == {"mean": None, "lo": None, "hi": None}
    d = paired_delta(pe, {k: {**v, "artist_unique@5": 0.5} for k, v in pe.items()}, "artist_unique@5")
    assert d["delta"] == pytest.approx(np.mean([0.2, 0.3, 0.4, 0.5]))


def test_paired_delta_requires_matching_groups():
    pe = _per_example()
    regrouped = {k: {**v, "group": "other"} for k, v in pe.items()}
    with pytest.raises(ValueError, match="group"):
        paired_delta(pe, regrouped, "precision@5", group_key="group")


def test_paired_delta_per_n_seeds_slice():
    pe = {f"e{i}": {"n_seeds": 5 if i % 2 else 20, "group": f"g{i // 2}", "precision@5": 0.0} for i in range(8)}
    b = {k: {**v, "precision@5": 0.2 if v["n_seeds"] == 5 else 0.0} for k, v in pe.items()}
    assert paired_delta(b, pe, "precision@5", group_key="group", n_seeds=5)["delta"] == pytest.approx(0.2)
    assert paired_delta(b, pe, "precision@5", group_key="group", n_seeds=20)["delta"] == pytest.approx(0.0)
    assert paired_delta(b, pe, "precision@5", group_key="group")["delta"] == pytest.approx(0.1)
