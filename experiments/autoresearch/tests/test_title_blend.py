"""title_clap blend options: adapter CLAP query and similarity-scaled title weight."""
import numpy as np
import pytest

from evaluation.examples import Example
from experiments.autoresearch.methods import adapter, title
from experiments.autoresearch.tests import test_stack
from experiments.autoresearch.tests.test_stack import Ctx


def _exs(*prompts):
    return [Example(f"e{i}", "ytm-test", p, (), (), frozenset(), {"n_seeds": 0})
            for i, p in enumerate(prompts)]


def _fake(monkeypatch, sims, clap_rows):
    """Title says [0, 1] with match sim per example; CLAP says clap_rows."""
    ts = {f"e{i}": (np.array([0, 1]), np.array([1.0, 0.5]), None if s is None else True, s)
          for i, s in enumerate(sims)}
    monkeypatch.setattr(title, "title_scores", lambda ex, store, cfg: ts)
    monkeypatch.setattr(title, "_search", lambda q, ex, store, ctx, k: {
        e.example_id: np.array(clap_rows) for e in ex})


def test_lam_sim_scales_title_weight(monkeypatch):
    store = test_stack._setup(monkeypatch)
    ctx = Ctx(store, {})
    _fake(monkeypatch, [1.0, 0.5, None], [1, 0])
    ex = _exs("a", "b", "c")
    c = {"lam": 0.9, "k_out": 2}
    fixed = title.title_clap(ex, store, c, ctx)
    assert [r[:2] for r in fixed.values()] == [[0, 1]] * 2 + [[1, 0]]    # fallback: CLAP alone
    sim = title.title_clap(ex, store, {**c, "lam_mode": "sim"}, ctx)
    assert sim["e0"][:2] == [0, 1]       # s=1 equals fixed
    assert sim["e1"][:2] == [1, 0]       # s=0.5 -> lam_eff 0.45, CLAP wins
    assert sim["e2"][:2] == [1, 0]       # popularity fallback unchanged


def test_lam_sim_clips(monkeypatch):
    store = test_stack._setup(monkeypatch)
    _fake(monkeypatch, [1.7, -0.3], [1, 0])
    out = title.title_clap(_exs("a", "b"), store, {"lam": 0.9, "k_out": 2, "lam_mode": "sim"},
                           Ctx(store, {}))
    assert out["e0"][:2] == [0, 1] and out["e1"][:2] == [1, 0]


def test_adapter_query_path(monkeypatch):
    store = test_stack._setup(monkeypatch)
    ctx = Ctx(store, {})
    seen = {}

    def fake(examples, st, cfg, c):
        seen["cfg"] = cfg
        return {e.example_id: store.vectors[5] for e in examples}
    monkeypatch.setattr(adapter, "adapter_queries", fake)
    ex = _exs("zzzqqq")                                     # popularity fallback -> CLAP alone
    c = {"lam": 0.5, "k_out": 3, "clap_query": "adapter", "adapter_checkpoint": "ck"}
    out = title.title_clap(ex, store, c, ctx)
    assert seen["cfg"] == {"checkpoint": "ck"}
    assert out["e0"][0] == 5                                # nearest to the adapter query is row 5
    raw = title.title_clap(ex, store, {"lam": 0.5, "k_out": 3}, ctx)
    assert raw["e0"][0] == 0                                # raw path: Ctx text vectors = row 0


def test_adapter_query_requires_checkpoint(monkeypatch):
    store = test_stack._setup(monkeypatch)
    with pytest.raises(ValueError, match="adapter_checkpoint"):
        title.title_clap(_exs("rock"), store, {"clap_query": "adapter"}, Ctx(store, {}))


def test_unknown_options_rejected(monkeypatch):
    store = test_stack._setup(monkeypatch)
    for bad in ({"clap_query": "x"}, {"lam_mode": "x"}):
        with pytest.raises(ValueError):
            title.title_clap(_exs("rock"), store, bad, Ctx(store, {}))
