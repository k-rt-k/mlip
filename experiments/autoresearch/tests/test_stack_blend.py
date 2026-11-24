"""stack `title_blend: fallback`: title list merged with the fallback list per request."""
import numpy as np

from experiments.autoresearch.methods import stack, title as T
from experiments.autoresearch.tests.test_stack import Ctx, _ex, _setup

FB = [7, 6, 5, 4, 3, 2, 1, 0]
CFG = {"k_out": 8, "title": {"lam": 0.95}, "fallback": "pop_rerank"}


def _fake(monkeypatch):
    monkeypatch.setattr(stack, "_fallback", lambda cfg: (lambda g, s, c, x: {e.example_id: list(FB) for e in g}, {}))


def _expect(store, e, w):
    rows = T.title_scores([e], store, stack._title_cfg(CFG))[e.example_id][0]
    t, f = T._rank_norm(rows, T.POOL), T._rank_norm(np.asarray(FB), T.POOL)
    m = {r: w * t.get(r, 0.0) + (1 - w) * f.get(r, 0.0) for r in set(t) | set(f)}
    return sorted(m, key=lambda r: (-m[r], r))


def _run(store, e, **kw):
    return stack._prompt_lists([e], store, {**CFG, **kw}, Ctx(store, {}), {e.example_id: "exact"})[e.example_id][0]


def test_blend_matches_hand_merge_and_labels_title(monkeypatch):
    store = _setup(monkeypatch)
    _fake(monkeypatch)
    e = _ex(prompt="rock")
    for w in (0.5, 0.8):
        got = _run(store, e, title_blend="fallback", title_blend_lam=w)
        assert list(got) == _expect(store, e, w)[:len(got)]
    out = stack._prompt_lists([e], store, {**CFG, "title_blend": "fallback"}, Ctx(store, {}), {"e": "exact"})
    assert out["e"][1] == "title"


def test_blend_lam_one_is_title_order(monkeypatch):
    store = _setup(monkeypatch)
    _fake(monkeypatch)
    e = _ex(prompt="rock")
    rows = T.title_scores([e], store, stack._title_cfg(CFG))["e"][0]
    got = _run(store, e, title_blend="fallback", title_blend_lam=1.0)
    assert list(got[:len(rows)]) == [int(r) for r in rows][:len(got)]


def test_blend_sim_mode_scales_lam(monkeypatch):
    store = _setup(monkeypatch)
    _fake(monkeypatch)
    e = _ex(prompt="rock")
    cfg = {**CFG, "title": {"lam": 0.95, "lam_mode": "sim"}}
    s = T.title_scores([e], store, stack._title_cfg(cfg))["e"][3]
    got = stack._prompt_lists([e], store, {**cfg, "title_blend": "fallback", "title_blend_lam": 0.5}, Ctx(store, {}),
                              {"e": "exact"})["e"][0]
    assert list(got) == _expect(store, e, 0.5 * min(max(float(s), 0.0), 1.0))[:len(got)]


def test_default_is_title_clap(monkeypatch):
    store = _setup(monkeypatch)
    _fake(monkeypatch)
    e = _ex(prompt="rock")
    ctx = Ctx(store, {})
    ref = T.title_clap([e], store, stack._title_cfg(CFG), ctx)["e"]
    assert list(_run(store, e)) == list(ref)
    assert list(_run(store, e, title_blend="clap")) == list(ref)
