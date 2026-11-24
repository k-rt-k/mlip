"""Learned fallback serving (fallback_rerank) on a toy catalog with a checkpoint written in tmp."""
import hashlib
import json
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from autoresearch.text_cache import CLAP_REVISION
from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.train_matrix import TrainMatrix
from retrieval.gpu_rank import NumpyExactIndex
from experiments.autoresearch.methods import adapter, fallback_features as ff, fallback_rerank as fr
from experiments.autoresearch.methods import ltr_features as lf, title

N, D = 8, 4
PLS = [("rock", [0, 1, 2, 3]), ("rock", [0, 1, 4]), ("rock", [1, 2, 5]), ("chill", [3, 4, 6]),
       ("chill", [4, 6, 7]), ("chill vibes", [6, 7]), ("party", [0, 5, 7]), ("party", [5, 6])]
IDS = [f"t{i}" for i in range(N)]
KEYS = [f"k{i}" for i in range(N - 1)] + ["k6"]          # rows 6 and 7 share a recording key
FCFG = {"adapter": "ad", "candidate_k": N, "beta": 8.0, "cand": 5, "artist_top": 100, "coh_top": 20}


def _sha(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


STAMP = {"archive_sha256": "a", "exclude_pids_sha256": "e", "ids_sha256": _sha(IDS), "n_ids": N}


class Ctx:
    def __init__(self, store):
        self.store, self.ranker = store, NumpyExactIndex(store.vectors)

    def text_vectors(self, texts):
        return np.tile(self.store.vectors[0], (len(texts), 1))


@pytest.fixture
def env(tmp_path, monkeypatch):
    import evaluation.train_matrix as tmod
    for mod in (adapter, tmod, fr):
        monkeypatch.setattr(mod, "data_path", lambda *p: tmp_path.joinpath(*p))
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / f"train-matrix-{_sha(IDS)[:16]}.json").write_text(
        json.dumps({k: STAMP[k] for k in ("archive_sha256", "exclude_pids_sha256", "ids_sha256")}))
    ad = tmp_path / "ad"
    ad.mkdir()
    (ad / "meta.json").write_text(json.dumps({"config": {"arch": "linear", "clap_revision": CLAP_REVISION},
                                              "train_matrix_stamp": STAMP}))
    np.savez(ad / "weights.npz", lin_weight=np.eye(D), lin_bias=np.zeros(D))
    rows = [r for r, (_, t) in enumerate(PLS) for _ in t]
    X = sp.csr_matrix((np.ones(len(rows), "float32"), (rows, [c for _, t in PLS for c in t])),
                      shape=(len(PLS), N))
    tm = TrainMatrix(X, [n for n, _ in PLS], np.arange(len(PLS)), np.zeros(len(PLS), int))
    monkeypatch.setattr(title, "load_train_matrix", lambda ids: tm)
    for c in (adapter._CACHE, fr._CACHE, title._CACHE, lf._CACHE, ff._CACHE):
        c.clear()
    v = np.random.default_rng(0).normal(size=(N, D)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    occ = np.asarray(X.sum(axis=0)).ravel().astype("int64")
    store = CatalogStore(IDS, v, KEYS, occ, ["a", "a", "b", "b", "c", "c", "", ""],
                         {i: n for n, i in enumerate(IDS)})
    return tmp_path, store


def _model(flist, prefer_low_base):
    """Logistic regression whose label is the sign of `base`: monotone in base, other columns noise."""
    rng = np.random.default_rng(0)
    F = rng.normal(size=(200, len(flist)))
    b = F[:, flist.index("base")] if "base" in flist else F[:, 0]
    return LogisticRegression().fit(F, b < 0 if prefer_low_base else b > 0)


def _ckpt(tmp_path, name="fb", flist=("base", "a_sim"), prefer_low_base=True, fcfg=FCFG, stamp=STAMP):
    d = tmp_path / name
    d.mkdir()
    flist = list(flist)
    with open(d / "model.pkl", "wb") as f:
        pickle.dump(_model([x for x in flist if x in ff.FEATURES] or ["base"], prefer_low_base), f)
    meta = {"config": {"features": {**fcfg, "n": 10}, "model": {}, "features_list": flist},
            "adapter_checkpoint": fcfg["adapter"], "train_matrix_stamp": stamp}
    (d / "meta.json").write_text(json.dumps(meta))
    return name


def _ex(eid="e", prompt="zzz", seeds=(), n_seeds=0):
    return Example(eid, "mpd-dev", prompt, tuple(IDS[r] for r in seeds), tuple(KEYS[r] for r in seeds),
                   frozenset(), {"n_seeds": n_seeds})


def _base_order(store):
    """Fixed-score order of the full search (what the fallback would return without the model)."""
    tr = lf.train_data(store)
    s, r = Ctx(store).ranker.search(store.vectors[:1], N)
    return [int(x) for x in ff.candidates(s[0], r[0], store, ff.occ_vector(tr), 8.0, N)[0]]


def test_output_length_seeds_dupes_deterministic(env):
    tmp, store = env
    ck = _ckpt(tmp)
    exs = [_ex("a", seeds=(1,), n_seeds=1), _ex("b"), _ex("c", prompt=None)]
    cfg = {"checkpoint": ck, "k_out": 3}
    out = fr.fallback_rerank(exs, store, cfg, Ctx(store))
    assert out["c"] == []
    assert len(out["a"]) == 4 and len(out["b"]) == 3
    for eid, seeds in (("a", {"k1"}), ("b", set())):
        keys = [store.keys[r] for r in out[eid]]
        assert len(set(keys)) == len(keys) and not set(keys) & seeds
    assert fr.fallback_rerank(exs, store, cfg, Ctx(store)) == out
    alone = fr.fallback_rerank([exs[1]], store, cfg, Ctx(store))   # per-example pure
    assert alone["b"] == out["b"]


def _dedup(rows):
    seen, out = set(), []
    for r in rows:
        if KEYS[r] not in seen:
            seen.add(KEYS[r]); out.append(r)
    return out


def test_model_score_changes_order(env):
    tmp, store = env
    base = _base_order(store)
    run = lambda ck: fr.fallback_rerank([_ex()], store, {"checkpoint": ck, "k_out": 8}, Ctx(store))["e"]
    hi = run(_ckpt(tmp, "hi", flist=("base",), prefer_low_base=False))
    lo = run(_ckpt(tmp, "lo", flist=("base",)))
    assert hi == _dedup(base)                                # model agreeing with base keeps its order
    assert lo == _dedup(base[:5][::-1] + base[5:])           # top `cand` reversed, tail in fixed order


def test_refuses_unknown_features(env):
    tmp, store = env
    with pytest.raises(RuntimeError, match="FEATURES"):
        fr.fallback_rerank([_ex()], store, {"checkpoint": _ckpt(tmp, flist=("base", "bogus"))}, Ctx(store))


@pytest.mark.parametrize("key,val", [("candidate_k", 4), ("beta", 2.0), ("cand", 3)])
def test_refuses_mismatched_feature_option(env, key, val):
    tmp, store = env
    with pytest.raises(ValueError, match=key):
        fr.fallback_rerank([_ex()], store, {"checkpoint": _ckpt(tmp), key: val}, Ctx(store))


def test_matching_option_accepted(env):
    tmp, store = env
    out = fr.fallback_rerank([_ex()], store, {"checkpoint": _ckpt(tmp), "candidate_k": N, "beta": 8},
                             Ctx(store))
    assert out["e"]


def test_refuses_stale_stamp(env):
    tmp, store = env
    with pytest.raises(RuntimeError, match="stamp"):
        fr.fallback_rerank([_ex()], store, {"checkpoint": _ckpt(tmp, stamp={**STAMP, "archive_sha256": "x"})},
                           Ctx(store))
