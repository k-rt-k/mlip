"""Semantic (CLAP text cosine) title matching: top-m, weights, routing, union, exclusion, defaults."""
import numpy as np
import pytest

from evaluation.examples import Example
from experiments.autoresearch.methods import stack, title
from experiments.autoresearch.tests import test_title_out
from experiments.autoresearch.title_buckets import bucket

VEC = {"rock": (1, 0, 0), "chill": (0, 1, 0), "party": (0, 0, 1), "chill vibes": (0, .6, .8),
       "sunny": (.8, .6, 0), "gloom": (0, -.8, .6), "zzz": (.5, .5, .7071)}


class TCtx:
    """text_vectors from a fixed table of unit vectors; unknown strings get (0, 0, 0)."""
    def __init__(self):
        self.calls = []

    def text_vectors(self, texts):
        self.calls.append(list(texts))
        return np.asarray([VEC.get(t, (0, 0, 0)) for t in texts], dtype="float32")


def _store(monkeypatch):
    return test_title_out._setup(monkeypatch)


def _exs(*prompts):
    return test_title_out._exs(*prompts)


CLAP = {"title_match": "clap", "clap_min_count": 2, "m": 2}


def test_semantic_matrix_cached_and_min_count(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    idx = title._index(store)
    M, ids = idx.semantic(ctx, 2)
    assert set(idx.uniq[ids]) >= {"rock", "chill", "party"} and "chill vibes" not in set(idx.uniq[ids])
    assert M.shape == (len(ids), 3) and idx.semantic(ctx, 2)[0] is M and len(ctx.calls) == 1
    assert "chill vibes" in set(idx.uniq[idx.semantic(ctx, 1)[1]])


def test_clap_top_m_and_weights(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    rows, scores, flag, s = title.title_scores(_exs("sunny"), store, CLAP, ctx)["e0"]
    assert flag is True and s == pytest.approx(0.8)
    # rock playlists (0,1,2) weight .8, chill (3,4) weight .6 (party cos 0 is outside top-2)
    got = dict(zip(rows.tolist(), scores.tolist()))
    assert got[1] > got[3] and 6 in got and 5 in got
    # a track only in chill playlists, e.g. col 6, scores 0.6 * 3 playlists? chill: [3,4,6],[4,6,7]
    assert got[6] == pytest.approx(0.6 * 2) and got[7] == pytest.approx(0.6)
    r2 = title.title_scores(_exs("sunny"), store, {**CLAP, "clap_p": 2.0}, ctx)["e0"]
    assert dict(zip(r2[0].tolist(), r2[1].tolist()))[7] == pytest.approx(0.36)


def test_min_clap_filters_titles(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    rows, scores, flag, s = title.title_scores(_exs("sunny"), store, {**CLAP, "title_min_clap": 0.7}, ctx)["e0"]
    assert s == pytest.approx(0.8) and 7 not in rows      # chill (.6) dropped
    none = title.title_scores(_exs("zzz"), store, {**CLAP, "title_min_clap": 0.9}, ctx)["e0"]
    assert none[2] is None and none[3] is None            # popularity fallback


def test_exact_still_exact_under_clap(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    sc = title.title_scores(_exs("rock"), store, CLAP, ctx)["e0"]
    assert sc[2] is False and sc[3] == 1.0
    dup = title.title_scores(_exs("rock"), store, {**CLAP, "dup_sim": 0.8}, ctx)["e0"]
    assert dup[2] is None            # no exact lookup; the 'rock' title is banned as a duplicate


def test_dup_filter_bans_same_titles_for_clap(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    # "rock" request, vector identical to title "rock": banned by tfidf dup, so best cos < 1
    sc = title.title_scores(_exs("rock"), store, {**CLAP, "dup_sim": 0.8, "m": 1}, ctx)["e0"]
    assert sc[2] is None and sc[3] is None     # only the banned 'rock' title had cosine > 0
    free = title.title_scores(_exs("rock"), store, {**CLAP, "m": 1}, ctx)["e0"]
    assert free[3] == 1.0


def test_excluded_titles_never_returned(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    cb = bucket("chill")
    idx = title._index(store, frozenset({cb}))
    M, ids = idx.semantic(ctx, 1)
    assert "chill" not in set(idx.uniq[ids])
    sc = title.title_scores(_exs("chill"), store, {**CLAP, "exclude_buckets": [cb]}, ctx)["e0"]
    assert sc[2] is None                                 # excluded exact title unreachable, no other cos > 0
    assert title._index(store).semantic(ctx, 1)[0].shape[0] == M.shape[0] + 1


def test_ctx_required(monkeypatch):
    store = _store(monkeypatch)
    for mode in ("clap", "union"):
        with pytest.raises(ValueError):
            title.title_scores(_exs("sunny"), store, {"title_match": mode})
        with pytest.raises(ValueError):
            stack.title_match_kind(_exs("sunny"), store, {"title": {"title_match": mode}})
    title.title_scores(_exs("sunny"), store, {})      # tfidf default needs no ctx


def test_union_scales_each_side_to_one(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    exs = _exs("chill vibez")
    tf = title.title_scores(exs, store, {"m": 2}, ctx)["e0"]
    cl = title.title_scores(exs, store, CLAP, ctx)["e0"]       # unknown text -> zero vec: no clap match
    assert cl[2] is None
    un = title.title_scores(exs, store, {**CLAP, "title_match": "union"}, ctx)["e0"]
    assert un[2] is True and un[3] == pytest.approx(tf[3])
    sunny = title.title_scores(_exs("sunny"), store, {**CLAP, "title_match": "union"}, ctx)["e0"]
    assert sunny[3] >= 0.8 and sunny[2] is True


def test_routing(monkeypatch):
    store, ctx = _store(monkeypatch), TCtx()
    exs = _exs("rock", "sunny", "zzz", "gloom")
    base = {"title": {"title_match": "clap", "clap_min_count": 2}}
    k = stack.title_match_kind(exs, store, base, ctx)
    assert k == {"e0": "exact", "e1": "semantic", "e2": "none", "e3": "none"}   # zzz best .6<.8
    k = stack.title_match_kind(exs, store, {**base, "title_min_clap": 0.5}, ctx)
    assert k["e2"] == "semantic"
    u = stack.title_match_kind(_exs("chill vibez", "sunny", "qqqqq"), store,
                               {"title": {"title_match": "union", "clap_min_count": 2}}, ctx)
    assert u == {"e0": "tfidf", "e1": "semantic", "e2": "none"}


def test_defaults_unchanged(monkeypatch):
    store = _store(monkeypatch)
    exs = _exs("rock", "chill vibez", "zzzqqq")
    a = title.title_scores(exs, store, {})
    b = title.title_scores(exs, store, {"title_match": "tfidf"}, TCtx())
    for k in a:
        assert a[k][2:] == b[k][2:] and np.array_equal(a[k][0], b[k][0])
    assert stack.title_match_kind(exs, store, {}) == stack.title_match_kind(exs, store, {}, TCtx())
