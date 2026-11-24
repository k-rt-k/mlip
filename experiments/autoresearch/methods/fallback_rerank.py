"""fallback_rerank (prompt mode): learned second stage over the adapter + popularity text fallback.

Per example: CLAP text -> adapter (the checkpoint's) -> top `candidate_k` search (no seed exclusion,
as in training) -> fixed-score order (`fallback_features.candidates`, train-matrix counts) -> the model
reorders the top `cand` (ties: fixed-score rank); the rest of the search list follows in fixed-score
order; seeds and duplicate recordings are dropped last (`pop._select`).

Config: `checkpoint` (dir relative to the data root, written by
`experiments.autoresearch.train_fallback_rerank`), `k_out`. Feature options (candidate_k, beta, cand,
artist_top, coh_top) come from the checkpoint; a cfg value that differs is refused.
"""
import json
import pickle

import numpy as np

from autoresearch.paths import data_path
from evaluation.train_matrix import check_train_stamp
from experiments.autoresearch.methods import adapter
from experiments.autoresearch.methods.baselines import K_OUT, out_len
from experiments.autoresearch.methods.fallback_features import FEATURES, candidates, features, occ_vector
from experiments.autoresearch.methods.ltr_features import train_data
from experiments.autoresearch.methods.pop import _select
from experiments.autoresearch.methods.title import normalize

_CACHE: dict = {}
THREADS = 8
OPTIONS = ("candidate_k", "beta", "cand", "artist_top", "coh_top")


def load_checkpoint(path: str, store) -> tuple[object, dict]:
    """(model, meta), verified against the train-matrix stamp, FEATURES and the adapter checkpoint
    (stamp + CLAP revision); cached per path and store."""
    hit = _CACHE.get((path, id(store)))
    if hit is None:
        d = data_path(path)
        meta = json.loads((d / "meta.json").read_text())
        check_train_stamp(meta["train_matrix_stamp"], store, path)
        bad = set(meta["config"]["features_list"]) - set(FEATURES)
        if bad:
            raise RuntimeError(f"{path}: features {sorted(bad)} not in fallback_features.FEATURES")
        adapter.load_checkpoint(meta["adapter_checkpoint"], store)
        with open(d / "model.pkl", "rb") as f:
            hit = _CACHE[(path, id(store))] = (pickle.load(f), meta)
    return hit


def feature_options(cfg: dict, meta: dict) -> dict:
    """The checkpoint's feature options; refuse a cfg value that differs from training."""
    fcfg = meta["config"]["features"]
    for k in OPTIONS:
        if k in cfg and cfg[k] != fcfg[k]:
            raise ValueError(f"{k}={cfg[k]!r} differs from the checkpoint's {fcfg[k]!r}")
    return {k: fcfg[k] for k in OPTIONS}


def rerank_order(rows, model_score, n_head) -> np.ndarray:
    """Head (first n_head of fixed-score `rows`) by model score, ties to fixed rank; then the tail."""
    head = np.lexsort((np.arange(n_head), -np.asarray(model_score)))
    return np.concatenate([rows[:n_head][head], rows[n_head:]])


def fallback_rerank(examples, store, cfg, ctx):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(THREADS):   # the CPU is shared with other experiments
        return _fallback_rerank(examples, store, cfg, ctx)


def _fallback_rerank(examples, store, cfg, ctx):
    out = {e.example_id: [] for e in examples}
    model, meta = load_checkpoint(cfg["checkpoint"], store)
    opt = feature_options(cfg, meta)
    todo = [e for e in examples if e.prompt is not None]
    if not todo:
        return out
    cols = [FEATURES.index(f) for f in meta["config"]["features_list"]]
    tr, k_out = train_data(store), cfg.get("k_out", K_OUT)
    occ = occ_vector(tr)
    texts = ctx.text_vectors([normalize(e.prompt) or e.prompt for e in todo])   # as adapter_queries
    q = adapter.apply_adapter(adapter.load_checkpoint(meta["adapter_checkpoint"], store), texts)
    sc, found = ctx.ranker.search(q, min(opt["candidate_k"], len(store.ids)))
    for e, t, s, r in zip(todo, texts, sc, found):
        m = r >= 0
        if not m.any():
            continue
        rows, _, z, sim, a_rank = candidates(s[m], r[m], store, occ, opt["beta"], int(m.sum()))
        n = min(opt["cand"], len(rows))
        F = features(tr, store, t, rows[:n], z[:n], sim[:n], a_rank[:n], beta=opt["beta"], drop=None,
                     artist_top=opt["artist_top"], coh_top=opt["coh_top"])
        order = rerank_order(rows, model.predict_proba(F[:, cols])[:, 1], n)
        out[e.example_id] = _select(order, store, e, {}, out_len(e, k_out))
    return out
