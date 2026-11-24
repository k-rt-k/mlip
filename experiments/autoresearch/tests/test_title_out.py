"""Title-out: excluded buckets are unreachable, duplicate filter, routing, checkpoint guard."""
import json

import numpy as np
import pytest

from evaluation.examples import Example
from experiments.autoresearch.methods import adapter, stack, title
from experiments.autoresearch.tests import test_stack
from experiments.autoresearch.tests.test_stack import Ctx
from experiments.autoresearch.title_buckets import bucket

CHILL_B = bucket("chill")      # "chill vibes" and "rock"/"party" fall in other buckets
EXTRA = [("rock music", [0, 4]), ("rock music", [2, 5]), ("chill songs", [3, 7]), ("chill songs", [4, 6]),
         ("good vibes", [1, 5]), ("good vibes", [2, 7])]
CFG = {"k_out": 3, "fallback": "pop_rerank", "fallback_opts": {"candidate_k": 8, "beta": 1.0}}


def _setup(monkeypatch):
    """test_stack's toy store with extra titles so TF-IDF (min_df=2) survives excluding 'chill'."""
    monkeypatch.setattr(test_stack, "PLS", test_stack.PLS + EXTRA)
    return test_stack._setup(monkeypatch)


def _exs(*prompts):
    return [Example(f"e{i}", "ytm-test", p, (), (), frozenset(), {"n_seeds": 0})
            for i, p in enumerate(prompts)]


def test_excluded_title_unreachable(monkeypatch):
    store = _setup(monkeypatch)
    full, out = title._index(store), title._index(store, frozenset({CHILL_B}))
    assert out is not full and title._index(store, frozenset({CHILL_B})) is out
    assert "chill" in full.tid and "chill" not in out.tid
    assert out.n_excluded == 1 and out.reachable_excluded() == 0
    assert full.n_excluded == 0
    assert (out.tm.X != full.tm.X).nnz == 0
    assert "rock" in out.tid
    nb, best = out.neighbours(["chill vibes"], 20, 1.0, return_best=True)
    chill_rows = {3, 4}                      # playlists titled "chill"
    assert not chill_rows & set(nb[0].indices)
    assert "chill" not in out.uniq[out.keep]


def test_dup_filter_blocks_self_but_not_substring(monkeypatch):
    store = _setup(monkeypatch)
    idx = title._index(store)
    nb, best = idx.neighbours(["chill vibes"], 20, 1.0, max_sim=0.8, return_best=True)
    assert 5 not in nb[0].indices            # "chill vibes" playlist dropped
    assert {3, 4} & set(nb[0].indices)       # "chill" still usable
    assert best[0] is not None and best[0] < 0.8
    sc = title.title_scores(_exs("chill vibes"), store, {"dup_sim": 0.8})["e0"]
    assert 6 in sc[0] and sc[2] is True and sc[3] < 0.8     # no exact lookup; tfidf only
    assert 7 in sc[0]


def test_title_scores_fourth_element(monkeypatch):
    store = _setup(monkeypatch)
    sc = title.title_scores(_exs("rock", "chill vibez", "zzzqqq"), store, {})
    assert sc["e0"][2] is False and sc["e0"][3] == 1.0
    assert sc["e1"][2] is True and 0 < sc["e1"][3] <= 1
    assert sc["e2"][2] is None and sc["e2"][3] is None


def test_title_match_kind_honours_exclusion_and_dup(monkeypatch):
    store = _setup(monkeypatch)
    exs = _exs("chill", "chill vibes", "rock")
    assert stack.title_match_kind(exs, store, {}) == {"e0": "exact", "e1": "exact", "e2": "exact"}
    kind = stack.title_match_kind(exs, store, {"title_exclude_buckets": [CHILL_B]})
    assert kind["e0"] != "exact" and kind["e1"] == "exact" and kind["e2"] == "exact"
    kind = stack.title_match_kind(exs, store, {"title_dup_sim": 0.8, "title_min_sim": 0.3})
    assert "exact" not in kind.values()
    assert kind["e1"] == "tfidf"             # "chill" remains, cosine below 0.8
    assert kind["e2"] == "none"


def test_defaults_identical(monkeypatch):
    store = _setup(monkeypatch)
    ex, ctx = _exs("rock", "chill vibez", "zzzqqq"), Ctx(store, {})
    base = title.title_scores(ex, store, {"m": 5})
    exp = title.title_scores(ex, store, {"m": 5, "exclude_buckets": [], "dup_sim": None})
    for k in base:
        assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
                   for a, b in zip(base[k], exp[k]))
    c = {"lam": 0.5, "k_out": 3}
    assert title.title_clap(ex, store, c, ctx) == title.title_clap(
        ex, store, {**c, "exclude_buckets": [], "dup_sim": None}, ctx)
    assert stack.stack(ex, store, CFG, ctx) == stack.stack(
        ex, store, {**CFG, "title_exclude_buckets": [], "title_dup_sim": None}, ctx)


def test_stack_logs_title_out(monkeypatch, capsys):
    store = _setup(monkeypatch)
    out = stack.stack(_exs("chill", "rock"), store, {**CFG, "title_exclude_buckets": [CHILL_B]},
                      Ctx(store, {}))
    assert all(out.values())
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("title-out")][0]
    assert "'n_excluded': 1" in line and "'reachable_excluded': 0" in line


def test_stack_raises_on_leak(monkeypatch):
    store = _setup(monkeypatch)
    monkeypatch.setattr(title.TitleIndex, "reachable_excluded", lambda self: 2)
    with pytest.raises(RuntimeError, match="leak"):
        stack.stack(_exs("rock"), store, {**CFG, "title_exclude_buckets": [CHILL_B]}, Ctx(store, {}))


def _meta(tmp_path, monkeypatch, config, name="ck"):
    (tmp_path / name).mkdir()
    (tmp_path / name / "meta.json").write_text(json.dumps({"config": config}))
    monkeypatch.setattr(adapter, "data_path", lambda p: tmp_path / p)
    return name


def test_check_excludes(tmp_path, monkeypatch):
    ck = _meta(tmp_path, monkeypatch, {"exclude_buckets": [0, 1, 2]})
    adapter.check_excludes(ck, [0, 1])
    adapter.check_excludes(ck, [])
    with pytest.raises(RuntimeError, match=r"missing \[3\]"):
        adapter.check_excludes(ck, [0, 3])
    old = _meta(tmp_path, monkeypatch, {}, "old")
    adapter.check_excludes(old, [])
    with pytest.raises(RuntimeError):
        adapter.check_excludes(old, [0])


def test_stack_checks_fallback_checkpoint(tmp_path, monkeypatch):
    store = _setup(monkeypatch)
    ck = _meta(tmp_path, monkeypatch, {"exclude_buckets": [CHILL_B]})
    monkeypatch.setattr(stack, "data_path", lambda p: tmp_path / p)
    cfg = {**CFG, "fallback": "adapter", "fallback_opts": {"checkpoint": ck},
           "title_exclude_buckets": [CHILL_B, 9]}
    with pytest.raises(RuntimeError, match="missing"):
        stack.stack(_exs("rock"), store, cfg, Ctx(store, {}))
    # learned fallback resolves the reranker's adapter via its meta
    (tmp_path / "rr").mkdir()
    (tmp_path / "rr" / "meta.json").write_text(json.dumps({"adapter_checkpoint": ck}))
    with pytest.raises(RuntimeError, match="missing"):
        stack.stack(_exs("rock"), store, {**cfg, "fallback": "learned",
                                          "fallback_opts": {"checkpoint": "rr"}}, Ctx(store, {}))
