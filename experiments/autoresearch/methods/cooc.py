"""MPD item-item co-occurrence (`item_knn`) and its CLAP hybrid (`cooc_clap`).

Training signal is only `load_train_matrix` (train playlists), cached per store at module level
(catalog-derived, not input-derived). Cold seeds (no co-occurrence) fall back to CLAP.
Options: alpha (divide by occ^alpha), gamma (weight playlists by len^-gamma), lam, cand_k, text_weight.
"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.methods.baselines import (
    K_OUT, TEXT_WEIGHT, _search, _text_queries, centroid, distinct_rows, out_len, seed_rows)

_CACHE: dict = {}


def _train(store):
    """(X, X.T, playlist lengths, occurrences) for this store object, built once."""
    hit = _CACHE.get(id(store))
    if hit is None or hit[0] is not store:
        m = load_train_matrix(store.ids)
        hit = (store, m.X, m.item_users(), np.maximum(m.X.getnnz(axis=1), 1).astype("float32"),
               np.maximum(np.asarray(m.X.sum(axis=0)).ravel(), 1).astype("float32"))
        _CACHE[id(store)] = hit
    return hit[1:]


def cooc_scores(store, seeds, alpha=0.0, gamma=0.0):
    """Dense float32 co-occurrence scores over all tracks (seeds zeroed), or None when cold."""
    X, XT, lens, occ = _train(store)
    s = np.fromiter(seeds, dtype=np.int64)
    if len(s) == 0:
        return None
    u = np.asarray(XT[s].sum(axis=0), dtype="float32").ravel()   # seeds contained per playlist
    if not u.any():
        return None
    if gamma:
        u = u / lens ** gamma
    sc = np.asarray(sp.csr_matrix(u) @ X).ravel()
    if alpha:
        sc = sc / occ ** alpha
    sc[s] = 0
    return sc if sc.any() else None


def _top(scores, store, k):
    """Top-k rows with positive score; ties by popularity then lower row (boundary ties kept)."""
    nz = np.flatnonzero(scores > 0)
    if len(nz) > k:
        thr = np.partition(scores[nz], len(nz) - k)[len(nz) - k]
        nz = nz[scores[nz] >= thr]
    return nz[np.lexsort((nz, -store.occurrences[nz], -scores[nz]))][:k]


def item_knn(examples, store, cfg, ctx):
    """Rank by seed-playlist co-occurrence; empty list for cold examples."""
    k_out, out = cfg.get("k_out", K_OUT), {}
    for e in examples:
        sc = cooc_scores(store, seed_rows(e, store), cfg.get("alpha", 0.0), cfg.get("gamma", 0.0))
        n = out_len(e, k_out)
        out[e.example_id] = [] if sc is None else distinct_rows(_top(sc, store, n * 3), store, e, n)
    return out


def _rank_norm(x):
    """Ascending rank scaled to [0, 1] (ties averaged)."""
    return (rankdata(x) - 1) / max(len(x) - 1, 1)


def _clap_queries(examples, ctx, w):
    """Deployed-fusion query per example: w*text + (1-w)*seed centroid (whichever exist)."""
    text = _text_queries(examples, ctx)
    out = {}
    for e in examples:
        t, c = text.get(e.example_id), centroid(ctx.seed_vectors(e))
        q = t if c is None else c if t is None else w * t + (1 - w) * c
        if q is not None:
            out[e.example_id] = np.asarray(q, "float32") / np.linalg.norm(q)
    return out


def cooc_clap(examples, store, cfg, ctx):
    """Rank-normalised blend lam*cooc + (1-lam)*CLAP over the union of both top-`cand_k` lists."""
    k_out, ck, lam = cfg.get("k_out", K_OUT), cfg.get("cand_k", 500), cfg.get("lam", 0.7)
    queries = _clap_queries(examples, ctx, cfg.get("text_weight", TEXT_WEIGHT))
    clap = _search(queries, examples, store, ctx, ck)
    out = {}
    for e in examples:
        n, q = out_len(e, k_out), queries.get(e.example_id)
        sc = cooc_scores(store, seed_rows(e, store), cfg.get("alpha", 0.0), cfg.get("gamma", 0.0))
        c_rows = np.asarray([r for r in clap.get(e.example_id, []) if r >= 0], dtype=np.int64)
        k_rows = _top(sc, store, ck) if sc is not None else np.zeros(0, dtype=np.int64)
        rows = np.union1d(c_rows, k_rows)
        if len(rows) == 0:
            out[e.example_id] = []
            continue
        if sc is None or q is None:   # cold seeds -> CLAP only; no CLAP query -> cooc only
            score = (store.vectors[rows] @ q) if sc is None else sc[rows]
        else:
            score = lam * _rank_norm(sc[rows]) + (1 - lam) * _rank_norm(store.vectors[rows] @ q)
        order = np.lexsort((rows, -store.occurrences[rows], -score))
        out[e.example_id] = distinct_rows(rows[order], store, e, n)
    return out
