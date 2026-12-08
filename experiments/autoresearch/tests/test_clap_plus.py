"""clap_plus on a toy store: routing per input mode, popular fallback, seed exclusion, blend extremes."""
import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.run_context import RunContext
from retrieval.gpu_rank import NumpyExactIndex
from experiments.autoresearch.methods import adapter, pop
from experiments.autoresearch.methods.clap_plus import blend, clap_plus, route

N, D = 40, 6


@pytest.fixture
def setup(monkeypatch):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(N, D)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"t{i}" for i in range(N)]
    keys = [f"k{i}" for i in range(N)]
    keys[7] = keys[6]                                   # rows 6 and 7 are one recording
    store = CatalogStore(ids, v, keys, rng.integers(0, 50, N).astype("int64"), [f"a{i}" for i in range(N)],
                         {i: n for n, i in enumerate(ids)})
    ad = {"arch": "linear", "lin_weight": np.eye(D), "lin_bias": np.zeros(D)}
    monkeypatch.setattr(adapter, "load_checkpoint", lambda path, s: ad)
    text = rng.normal(size=D).astype("float32")
    ctx = RunContext(store, encode_text=lambda texts: np.tile(text / np.linalg.norm(text), (len(texts), 1)),
                     direct_seeds={"vidX": v[30]})
    ctx._ranker = NumpyExactIndex(store.vectors)
    return store, ctx


def ex(eid, prompt=None, seed_ids=(), seed_keys=None, vids=None):
    seed_keys = tuple(seed_keys if seed_keys is not None else (f"k{s[1:]}" for s in seed_ids))
    meta = {"n_seeds": len(seed_keys), **({"seed_video_ids": vids} if vids else {})}
    return Example(eid, "", prompt, tuple(seed_ids), seed_keys, frozenset(), meta)


CFG = {"k_out": 5, "seeds": {"candidate_k": 30, "beta": 0.5}, "text": {"candidate_k": 30, "beta": 0.5},
       "both": {"w": 0.5, "candidate_k": 30, "beta": 0.5}}


def test_routes_each_input_mode(setup, capsys):
    store, ctx = setup
    exs = [ex("s", seed_ids=("t1", "t2")), ex("p", prompt="late night drive"),
           ex("b", prompt="late night drive", seed_ids=("t1",)),
           ex("d", seed_keys=("yt:vidX",), vids=["vidX"]),                    # direct seed vector only
           ex("u", prompt="x", seed_keys=("yt:none",), vids=["none"]),        # unusable seed: text
           ex("n", seed_keys=("yt:none",), vids=["none"]), ex("z")]           # no signal
    branch, _ = route(exs, store, CFG, ctx)
    assert branch == {"s": "seeds", "p": "text", "b": "both", "d": "seeds", "u": "text", "n": "popular",
                      "z": "popular"}
    out = clap_plus(exs, store, CFG, ctx)
    assert all(len(out[e.example_id]) == 5 + e.meta["n_seeds"] for e in exs)
    assert "clap_plus-branches {'seeds': 2, 'text': 2, 'both': 1, 'popular': 2}" in capsys.readouterr().out


def test_no_signal_returns_popular(setup):
    store, ctx = setup
    e = ex("z")
    assert clap_plus([e], store, CFG, ctx)["z"] == pop.popular([e], store, {"k_out": 5}, ctx)["z"]


def test_seeds_excluded_and_recordings_distinct(setup):
    store, ctx = setup
    for e in (ex("s", seed_ids=("t6", "t3")), ex("b", prompt="p", seed_ids=("t6", "t3"))):
        rows = clap_plus([e], store, CFG, ctx)[e.example_id]
        got = [store.keys[r] for r in rows]
        assert len(set(got)) == len(got) and not {"k6", "k3"} & set(got) and not {3, 6, 7} & set(rows)


def test_branches_match_existing_methods(setup):
    """Seeds branch = pop_rerank(centroid); text branch = adapter_text (stack's fallback)."""
    store, ctx = setup
    s, p = ex("s", seed_ids=("t1", "t2")), ex("p", prompt="late night drive")
    want_s = pop.pop_rerank([s], store, {"query": "centroid", **CFG["seeds"], "k_out": 5}, ctx)["s"]
    want_p = adapter.adapter_text([p], store, {"checkpoint": "ck", **CFG["text"], "k_out": 5}, ctx)["p"]
    out = clap_plus([s, p], store, CFG, ctx)
    assert out["s"] == want_s and out["p"] == want_p


def test_blend_extremes_equal_single_signal_paths(setup):
    """w=1 ranks like the text path, w=0 like the seed path (same seeds excluded, same options)."""
    store, ctx = setup
    both = ex("b", prompt="late night drive", seed_ids=("t1", "t2"))
    text_q = adapter.adapter_queries([both], store, {"checkpoint": "ck"}, ctx)
    want_text = pop.rerank_queries(text_q, [both], store, {**CFG["text"], "k_out": 5}, ctx)["b"]
    want_seeds = clap_plus([ex("b", seed_ids=("t1", "t2"))], store, CFG, ctx)["b"]
    at = {w: clap_plus([both], store, {**CFG, "both": {**CFG["both"], "w": w}}, ctx)["b"] for w in (1.0, 0.0, 0.5)}
    assert at[1.0] == want_text and at[0.0] == want_seeds
    assert want_text != want_seeds                     # the extremes are distinguishable here


def test_blend_normalises_and_handles_cancellation():
    np.testing.assert_allclose(np.linalg.norm(blend([1, 0], [0, 1], 0.3)), 1, rtol=1e-6)
    assert blend([1, 0], [-1, 0], 0.5) is None
