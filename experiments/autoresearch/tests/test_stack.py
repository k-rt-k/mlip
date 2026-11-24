"""Stack method on a toy store: natural-cold key/vector alignment and the fallback chain."""
import numpy as np
import pytest
import scipy.sparse as sp

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.train_matrix import TrainMatrix
from retrieval.gpu_rank import NumpyExactIndex
from experiments.autoresearch.methods import cooc, stack, title

N = 8
PLS = [("rock", [0, 1, 2, 3]), ("rock", [0, 1, 4]), ("rock", [1, 2, 5]), ("chill", [3, 4, 6]),
       ("chill", [4, 6, 7]), ("chill vibes", [6, 7]), ("party", [0, 5, 7]), ("party", [5, 6])]


class Ctx:
    def __init__(self, store, direct):
        self.store, self._d, self.ranker = store, direct, NumpyExactIndex(store.vectors)

    def _direct(self):
        return self._d

    def text_vectors(self, texts):
        return np.tile(self.store.vectors[0], (len(texts), 1))


def _setup(monkeypatch):
    rows = [r for r, (_, t) in enumerate(PLS) for _ in t]
    X = sp.csr_matrix((np.ones(len(rows), "float32"), (rows, [c for _, t in PLS for c in t])),
                      shape=(len(PLS), N))
    tm = TrainMatrix(X, [n for n, _ in PLS], np.arange(len(PLS)), np.zeros(len(PLS), int))
    for mod in (cooc, title):
        monkeypatch.setattr(mod, "load_train_matrix", lambda ids: tm)
    cooc._CACHE.clear(); title._CACHE.clear()
    v = np.random.default_rng(0).normal(size=(N, 4)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"t{i}" for i in range(N)]
    occ = np.asarray(X.sum(axis=0)).ravel().astype("int64")
    return CatalogStore(ids, v, [f"k{i}" for i in range(N)], occ, ["a"] * N, {i: n for n, i in enumerate(ids)})


def _ex(prompt=None, seed_ids=(), seed_keys=(), vids=None):
    meta = {"n_seeds": 5, **({"seed_video_ids": vids} if vids else {})}
    return Example("e", "ytm-test", prompt, tuple(seed_ids), tuple(seed_keys), frozenset(), meta)


def test_cold_key_vector_alignment(monkeypatch):
    store = _setup(monkeypatch)
    dv = {"vA": np.array([1, 0, 0, 0], "float32"), "vB": np.array([0, 1, 0, 0], "float32"),
          "vC": np.array([0, 0, 1, 0], "float32")}
    # keys: kx (cold, vB), k1 (warm via t1, has direct vC: not cold), ky (cold, no vector)
    e = _ex(seed_ids=["t1"], seed_keys=["kx", "k1", "ky"], vids=["vB", "vC", "vZ"])
    vecs = stack.cold_key_vectors(e, Ctx(store, dv), store)
    assert len(vecs) == 1 and np.array_equal(vecs[0], dv["vB"])


def test_seed_modes_warm_cold_and_empty(monkeypatch, capsys):
    store = _setup(monkeypatch)
    ctx = Ctx(store, {"vB": store.vectors[0]})
    warm = _ex(seed_ids=["t0", "t1"], seed_keys=["k0", "k1"])
    cold = _ex(seed_keys=["kx"], vids=["vB"])
    none = _ex()
    cfg = {"norm": "rrf", "k_out": 3, "bridge": {"min_occ": 1, "bridge_b": 3, "q": 1}}
    out = {}
    for name, e in (("w", warm), ("c", cold), ("n", none)):
        out[name] = stack.stack([e], store, cfg, ctx)["e"]
    assert out["w"] and not set(out["w"]) & {0, 1}
    assert out["c"] and out["n"]                       # cold seed bridges; empty -> popular
    assert "cold/none" in capsys.readouterr().out


def test_title_kind_and_prompt_fallback(monkeypatch):
    store = _setup(monkeypatch)
    ctx = Ctx(store, {})
    cfg = {"title_min_sim": 0.5, "k_out": 3, "title": {"lam": 0.95}, "fallback": "pop_rerank", "fallback_opts": {"candidate_k": 8, "beta": 1.0}}
    hits = [_ex(prompt="rock"), _ex(prompt="zzzqqq")]
    hits = [Example(f"e{i}", "ytm-test", h.prompt, (), (), frozenset(), h.meta) for i, h in enumerate(hits)]
    kind = stack.title_match_kind(hits, store, cfg)
    assert kind == {"e0": "exact", "e1": "none"}
    out = stack.stack(hits, store, cfg, ctx)
    assert out["e0"] and out["e1"]


def test_learned_fallback_routes_unmatched_titles(monkeypatch, capsys):
    store = _setup(monkeypatch)
    seen = {}

    def fake(examples, store_, cfg, ctx):
        seen.update(ids=[e.example_id for e in examples], cfg=cfg)
        return {e.example_id: [7, 6, 5] for e in examples}

    monkeypatch.setattr(stack.fallback_rerank, "fallback_rerank", fake)
    exs = [Example(f"e{i}", "ytm-test", p, (), (), frozenset(), {"n_seeds": 0})
           for i, p in enumerate(["rock", "zzzqqq"])]
    cfg = {"k_out": 3, "fallback": "learned", "fallback_opts": {"checkpoint": "ck"}}
    out = stack.stack(exs, store, cfg, Ctx(store, {}))
    assert seen == {"ids": ["e1"], "cfg": {"k_out": 3, "checkpoint": "ck"}}
    assert out["e1"] == [7, 6, 5] and out["e0"]
    assert "'none/learned': 1" in capsys.readouterr().out


def test_learned_fallback_requires_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        stack._fallback({"fallback": "learned"})
