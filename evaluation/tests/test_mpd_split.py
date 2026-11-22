"""Tests for Example IO, the MPD split builder and the mpd-sub subset."""
import json
import zipfile
from collections import Counter

import pytest

from evaluation.examples import Example, for_mode, load_examples, save_examples
from evaluation.mpd_split import build_split, build_subset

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


def test_subset(archive, catalog):
    ids, key_of = catalog
    s = _build(archive, catalog)
    exs = s["dev"] + s["test"]
    ids = ids | {f"f{i}" for i in range(4000)}  # filler so every decile has distractors
    key_rows = {}
    for i in sorted(ids):
        key_rows.setdefault(key_of.get(i, "mpd:" + i), []).append(i)
    occ = {i: k for k, i in enumerate(sorted(ids))}
    sub = build_subset(exs, key_rows, occ, n_distractors=100, seed=1)
    assert sub == sorted(set(sub))
    need = {i for e in exs for i in e.seed_ids}
    for e in exs:
        for k in e.hidden_keys:
            need.update(key_rows.get(k, []))
    assert need <= set(sub)
    extra = set(sub) - need
    order = sorted(occ, key=lambda i: (occ[i], i))
    size = len(order) // 10  # 5600 ids divide evenly
    deciles = Counter(min(order.index(i) // size, 9) for i in extra)
    assert len(deciles) == 10 and max(deciles.values()) - min(deciles.values()) <= 1
    assert sub == build_subset(exs, key_rows, occ, n_distractors=100, seed=1)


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
