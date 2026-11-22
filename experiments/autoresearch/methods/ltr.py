"""Learned reranker over the union of item_knn, title_match and CLAP (centroid / text) candidates.

Config: `checkpoint` (dir relative to the data root, written by `experiments.autoresearch.train_ltr`).
The checkpoint's train-matrix stamp must match the current cache stamp, or the method refuses.
Feature options (alpha, gamma, list sizes) come from the checkpoint so training and serving agree.
"""
import json
import pickle

import numpy as np

from autoresearch.paths import data_path
from experiments.autoresearch.methods.baselines import (
    K_OUT, _search, _text_queries, centroid, distinct_rows, out_len, seed_rows)
from experiments.autoresearch.methods.ltr_features import (
    FEATURES, MODE_FEATURES, example_features, mode_view, train_data)
from experiments.autoresearch.methods.title import _top

_CACHE: dict = {}
THREADS = 8


def load_checkpoint(path: str, store) -> tuple[dict, dict]:
    """(models by mode, meta), verified against the current train-matrix stamp and feature list."""
    from experiments.autoresearch.train_ltr import train_stamp
    hit = _CACHE.get(path)
    if hit is None:
        d = data_path(path)
        meta = json.loads((d / "meta.json").read_text())
        if meta["train_matrix_stamp"] != train_stamp(store):
            raise RuntimeError(f"{path}: train-matrix stamp differs from the current cache")
        if meta["config"]["features_list"] != FEATURES:
            raise RuntimeError(f"{path}: feature list differs from ltr_features.FEATURES")
        with open(d / "models.pkl", "rb") as f:
            hit = _CACHE[path] = (pickle.load(f), meta)
    return hit


def ltr(examples, store, cfg, ctx):
    """Score each example's mode candidates with the mode model; pad with popular tracks."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(THREADS):   # the CPU is shared with other experiments
        return _ltr(examples, store, cfg, ctx)


def _ltr(examples, store, cfg, ctx):
    models, meta = load_checkpoint(cfg["checkpoint"], store)
    mode, fcfg, k_out = cfg["mode"], meta["config"]["features"], cfg.get("k_out", K_OUT)
    if meta["mode_features"][mode] != MODE_FEATURES[mode]:
        raise RuntimeError(f"checkpoint features for {mode} differ from MODE_FEATURES")
    tr = train_data(store)
    text = _text_queries(examples, ctx) if mode != "seeds" else {}
    cents = {}
    if mode != "prompt":
        for e in examples:
            c = centroid(ctx.seed_vectors(e))
            if c is not None:
                cents[e.example_id] = c
    c_found = _search(cents, examples, store, ctx, fcfg["clap_k"])
    t_found = _search(text, examples, store, ctx, fcfg["clap_k"])
    pop = list(_top(store.occurrences.astype("float64"), 2000))
    views, out = {}, {}
    for e in examples:
        i = e.example_id
        rows, F, src = example_features(
            tr, store, seed_rows(e, store), e.prompt if mode != "seeds" else None,
            e.meta.get("n_seeds") or 0, cents.get(i), text.get(i), c_found.get(i), t_found.get(i), fcfg)
        views[i] = mode_view(rows, F, src, mode)[:2]
    ids = [i for i in views if len(views[i][0])]
    if ids:
        score = models[mode].predict_proba(np.concatenate([views[i][1] for i in ids]))[:, 1]
        cuts = np.cumsum([0] + [len(views[i][0]) for i in ids])
        for j, i in enumerate(ids):
            r, s = views[i][0], score[cuts[j]:cuts[j + 1]]
            out[i] = list(r[np.lexsort((r, -s))])
    return {e.example_id: distinct_rows(out.get(e.example_id, []) + pop, store, e, out_len(e, k_out))
            for e in examples}
