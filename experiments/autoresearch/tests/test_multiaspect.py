"""Multi-aspect split builder: pair eligibility, pairing, merged examples, aspect coverage, slicing."""
import json

import pytest

from experiments.autoresearch import compare, multiaspect as M
from experiments.autoresearch.title_buckets import HELDOUT, in_buckets


def test_pair_messages_carry_only_titles():
    m = M.build_pair_messages(M.pair_key("hindi", "morning commute"))
    assert '"hindi"' in m[1]["content"] and '"morning commute"' in m[1]["content"]


def test_eligible():
    assert M.eligible("Hindi", "morning commute")
    assert not M.eligible("Chill", "chill!")                 # same normalised title
    assert not M.eligible("chill vibes", "summer vibes")     # shared word
    assert not M.eligible("rock", "")


def _titles(n):
    return {pid: f"t{pid} x{pid}" for pid in range(n)}


def test_pair_pids_disjoint_same_side_deterministic(tmp_path):
    titles = _titles(60)
    calls = []

    def complete(msgs):
        calls.append(msgs)
        return "SKIP" if len(calls) % 4 == 0 else "Songs for both"
    p1 = M.pair_pids(titles, complete, tmp_path / "c.jsonl", seed=0)
    used = [pid for a, b, _ in p1 for pid in (a, b)]
    assert len(used) == len(set(used))                        # each playlist once
    for a, b, req in p1:
        assert in_buckets(titles[a], HELDOUT) == in_buckets(titles[b], HELDOUT)
        assert req == "Songs for both"
    n_calls = len(calls)
    assert M.pair_pids(titles, complete, tmp_path / "c.jsonl", seed=0) == p1   # rebuilt from cache
    assert len(calls) == n_calls


def _row(pid, n, seeds, hidden, title):
    return {"example_id": f"mpd-dev:{pid}:{n}", "split": "mpd-dev", "prompt": title, "seed_ids": seeds,
            "seed_keys": [f"k{s}" for s in seeds], "hidden_keys": hidden,
            "meta": {"n_seeds": n, "pid": pid, "title": title}}


def test_make_pair_examples():
    rows = [_row(1, 5, [1], ["a", "b"], "hindi"), _row(2, 5, [2], ["b", "c"], "commute"),
            _row(1, 20, [1, 3], ["a"], "hindi"), _row(2, 20, [2], ["c"], "commute")]
    out = M.make_pair_examples(rows, [(1, 2, "Hindi songs for my commute")], "mpd-dev-multi")
    assert [r["example_id"] for r in out] == ["mpd-dev-multi:1+2:5", "mpd-dev-multi:1+2:20"]
    r = out[0]
    assert r["prompt"] == "Hindi songs for my commute" and r["split"] == "mpd-dev-multi"
    assert r["hidden_keys"] == ["a", "b", "c"] and r["seed_keys"] == ["k1", "k2"] and r["seed_ids"] == [1, 2]
    assert r["meta"]["n_seeds"] == 5 and r["meta"]["titles"] == ["hindi", "commute"]
    assert r["meta"]["source_example_id"] == "pair:1+2" and "pid" not in r["meta"]
    assert r["meta"]["parts"] == [["a", "b"], ["b", "c"]]


def test_aspect_coverage():
    rows = [{"example_id": "e1", "seed_keys": [], "meta": {"parts": [["a", "b"], ["c"]]}},
            {"example_id": "e2", "seed_keys": ["c"], "meta": {"parts": [["a"], ["c", "d"]]}}]
    preds = {"e1": ["a", "x", "c"], "e2": ["a", "y"]}
    cov = M.aspect_coverage(preds, rows, k=3)
    assert cov["n"] == 2
    assert cov["both_hit"] == pytest.approx(0.5)              # e1 hits both parts, e2 only part A
    assert cov["one_side_only"] == pytest.approx(0.5)
    assert cov["min_recall"] == pytest.approx((0.5 + 0.0) / 2)   # e1 min(1/2, 1/1); e2 min(1, 0/1)
    assert cov["max_recall"] == pytest.approx((1.0 + 1.0) / 2)


def test_split_titles_tuple_and_slice(tmp_path, monkeypatch):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"example_id": "m", "prompt": "q", "meta": {"titles": ["a", "b"]}},
        {"example_id": "s", "prompt": "q", "meta": {"title": "a"}}]))
    monkeypatch.setattr(compare, "_split_path", lambda split: p)
    t = compare.split_titles("x")
    assert t == {"m": ("a", "b"), "s": "a"}
    # "a" -> bucket 0, "b" -> bucket 6: the pair is in the slice only if both titles are
    assert compare._in(t["s"], frozenset({0})) and not compare._in(t["m"], frozenset({0}))
    assert compare._in(t["m"], frozenset({0, 6}))


def test_main_refuses_held_out():
    for argv in (["--source", "mpd-test"], ["--out", "mpd-test"]):
        with pytest.raises(SystemExit):
            M.main(argv)
