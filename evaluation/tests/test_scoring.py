"""Scorer, guardrail, grouping and bootstrap tests on a hand-built 6-row store."""
import math

import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.scoring import aggregate, group_of, paired_delta, ranked_keys, score_example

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
    assert m["artist_unique@5"] == pytest.approx(4 / 5)
    assert set(m) == {"precision@5", "hit_rate@5", "ndcg@5", "recall@50", "pop_median@5",
                      "pop_p10@5", "obscure_share@5", "artist_unique@5"}


def test_score_example_empty_and_seed_only_lists(store):
    for rows in ([], [0, -1]):
        m = score_example(rows, store, ex())
        assert m["precision@5"] == 0 and m["recall@50"] == 0 and m["pop_median@5"] == 0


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
        assert set(part) == {"precision@5", "recall@50"}
        for s in part.values():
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
