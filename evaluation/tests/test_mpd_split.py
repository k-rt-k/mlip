"""Tests for Example IO, the MPD split builder and the mpd-sub subset."""
import json
import zipfile
from collections import Counter

import pytest

from evaluation.examples import Example, for_mode, load_examples, save_examples
from evaluation.mpd_split import build_split, build_subset, decile_hist, need_set, subset_stats

N_PL = 40


def _tracks(pid, n):
    return [f"t{pid}_{i}" for i in range(n)]


@pytest.fixture
def archive(tmp_path):
    pls = []
    for pid in range(N_PL):
        n = 10 if pid % 10 == 3 else 45          # pids 3,13,23,33 too short
        name = "12345" if pid % 10 == 7 else f"Mix {pid}"  # pids 7,17,27,37 numeric
        tr = _tracks(pid, n)
        if n > 40:
            tr[4] = tr[3]                         # a duplicate
        pls.append({"pid": pid, "name": name, "modified_at": 1,
                    "tracks": [{"track_uri": f"spotify:track:{t}"} for t in tr]})
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data/mpd.slice.0-999.json", json.dumps({"playlists": pls}))
    return path


@pytest.fixture
def catalog():
    # Every track except each playlist's last 5 is covered; one shared recording.
    ids = {f"t{p}_{i}" for p in range(N_PL) for i in range(40)}
    key_of = {"t0_30": "isrc:SHARED", "t0_31": "isrc:SHARED"}
    return ids, key_of


def _build(archive, catalog, **kw):
    ids, key_of = catalog
    return build_split(archive, ids, key_of, n_dev=10, n_test=8, **kw)


def test_determinism(archive, catalog, tmp_path):
    a, b = _build(archive, catalog), _build(archive, catalog)
    assert a == b
    assert save_examples(a["dev"], tmp_path / "x") == save_examples(b["dev"], tmp_path / "y")


def test_disjoint_and_exclude(archive, catalog):
    s = _build(archive, catalog)
    dev = {e.meta["pid"] for e in s["dev"]}
    test = {e.meta["pid"] for e in s["test"]}
    assert len(dev) == 10 and len(test) == 8 and not dev & test
    assert s["exclude_pids"] == sorted(dev | test)
    assert {e.split for e in s["dev"]} == {"mpd-dev"}
    assert {e.split for e in s["test"]} == {"mpd-test"}
    assert len(s["dev"]) == 20  # 2 seed sizes each


def test_seeds_and_hidden(archive, catalog):
    s = _build(archive, catalog)
    by = {}
    for e in s["dev"]:
        assert not set(e.seed_keys) & e.hidden_keys
        assert e.prompt == e.meta["title"]
        by[(e.meta["pid"], e.meta["n_seeds"])] = e
    for (pid, n), e in by.items():
        assert len(e.seed_ids) == n
        if n == 20:
            assert e.seed_ids[:5] == by[(pid, 5)].seed_ids
        assert e.example_id == f"mpd-dev:{pid}:{n}"
        assert len(set(e.seed_ids)) == n  # duplicates collapsed
        assert e.meta["reachable"] <= len(e.hidden_keys) + 1


def test_ineligible_never_appear(archive, catalog):
    ids, key_of = catalog
    s = build_split(archive, ids, key_of, n_dev=20, n_test=20)
    pids = {e.meta["pid"] for e in s["dev"] + s["test"]}
    assert pids.isdisjoint({3, 13, 23, 33, 7, 17, 27, 37})
    assert len(pids) == 32 and set(s["exclude_pids"]) == pids


def _subset_inputs(archive, catalog, filler=4000):
    ids, key_of = catalog
    exs = _build(archive, catalog)["dev"]
    ids = ids | {f"f{i}" for i in range(filler)}
    key_rows = {}
    for i in sorted(ids):
        key_rows.setdefault(key_of.get(i, "mpd:" + i), []).append(i)
    return exs, key_rows


def test_subset_includes_ytm_and_need(archive, catalog):
    exs, key_rows = _subset_inputs(archive, catalog)
    ytm = Example("ytm:1", "ytm-test", None, ("f1",), ("kf2",), frozenset({"kf3"}), {})
    key_rows.update({"kf2": ["f2"], "kf3": ["f3", "f4"]})
    sub = build_subset(exs + [ytm], key_rows, {}, target_total=200, seed=1)
    assert sub == sorted(set(sub))
    assert {"f1", "f2", "f3", "f4"} <= set(sub)
    assert need_set(exs, key_rows) <= set(sub)


def test_subset_total_and_oversized_need(archive, catalog):
    exs, key_rows = _subset_inputs(archive, catalog)
    need = need_set(exs, key_rows)
    assert len(build_subset(exs, key_rows, {}, target_total=len(need) + 300, seed=1)) == len(need) + 300
    assert set(build_subset(exs, key_rows, {}, target_total=len(need) - 1, seed=1)) == need


def _skewed(n=100_000, n_need=10_000):
    """Catalog c000000.. with occurrences = index; need-set heavily skewed to popular rows."""
    ids = [f"c{i:06d}" for i in range(n)]
    key_rows = {f"k{i}": [i_] for i, i_ in enumerate(ids)}
    occ = {i: k for k, i in enumerate(ids)}
    # need rows: decile d gets roughly (d+1)^2 share; deterministic picks
    need_idx = []
    weights = [(d + 1) ** 2 for d in range(10)]
    for d in range(10):
        m = n_need * weights[d] // sum(weights)
        lo = d * n // 10
        need_idx += [lo + 2 * j for j in range(m)]
    ex = Example("e", "mpd-dev", "p", (), (), frozenset(f"k{i}" for i in need_idx), {})
    return ids, key_rows, occ, ex


def test_subset_distractors_match_need_set_decile_mix():
    ids, key_rows, occ, ex = _skewed()
    sub = build_subset([ex], key_rows, occ, target_total=30_000, seed=3)
    need = need_set([ex], key_rows)
    assert len(sub) == 30_000 and need <= set(sub)
    st = subset_stats(sub, need, ids, occ)
    assert st["need_set_decile_hist"] == decile_hist(need, ids, occ)
    assert st["distractor_decile_hist"] == decile_hist(set(sub) - need, ids, occ)
    assert st["max_abs_share_diff"] <= 0.02, st
    flat = decile_hist(set(sub) - need, ids, occ)
    assert flat[9] > 5 * flat[0]        # no longer uniform: follows the need-set skew


def test_subset_shortfall_goes_to_adjacent_deciles():
    # 1,000-row catalog (100 per decile); need = 90 rows of the top decile + 10 of decile 8.
    n = 1000
    ids = [f"c{i:04d}" for i in range(n)]
    key_rows = {f"k{i}": [i_] for i, i_ in enumerate(ids)}
    occ = {i: k for k, i in enumerate(ids)}
    need_idx = list(range(900, 990)) + list(range(800, 810))
    ex = Example("e", "mpd-dev", "p", (), (), frozenset(f"k{i}" for i in need_idx), {})
    sub = build_subset([ex], key_rows, occ, target_total=300, seed=0)
    dist = decile_hist(set(sub) - need_set([ex], key_rows), ids, occ)
    # quotas: decile 9 -> 180, decile 8 -> 20. Decile 9 has only 10 non-need rows: all taken; its
    # 170 shortfall goes nearest-first (lower neighbour before upper): decile 8 takes its 70 spare
    # rows, then decile 7 takes the last 100.
    assert dist == [0, 0, 0, 0, 0, 0, 0, 100, 90, 10]
    assert len(sub) == 300


def test_subset_deterministic(archive, catalog):
    exs, key_rows = _subset_inputs(archive, catalog)
    t = len(need_set(exs, key_rows)) + 300
    a = build_subset(exs, key_rows, {}, target_total=t, seed=1)
    assert a == build_subset(exs, key_rows, {}, target_total=t, seed=1)
    assert a != build_subset(exs, key_rows, {}, target_total=t, seed=2)


def test_example_io_and_modes(tmp_path):
    a = Example("e1", "ytm-test", "p", ("a",), ("k",), frozenset({"x", "y"}), {"n": 1})
    b = Example("e2", "ytm-test", None, ("a",), ("k",), frozenset(), {})
    c = Example("e3", "ytm-test", "p", (), (), frozenset(), {})
    h = save_examples([a, b, c], tmp_path / "e.jsonl")
    assert len(h) == 64
    assert load_examples(tmp_path / "e.jsonl") == [a, b, c]
    assert for_mode([a, b, c], "prompt") == [a, c]
    assert for_mode([a, b, c], "seeds") == [a, b]
    assert for_mode([a, b, c], "both") == [a]
