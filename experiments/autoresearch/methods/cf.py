"""Stronger CF for seeds: position-weighted item_knn, RP3beta, and playlist-kNN.

Reuses cooc.py's cached train matrix and ranking helpers. Seed order is playlist order, so
`rho` upweights later seeds: w_i = (i+1)^rho / sum. Cold examples return [].
Options: alpha, gamma, rho (item_knn); beta, rho (rp3beta); K, p, rho (playlist_knn).
"""
import numpy as np
import scipy.sparse as sp

from experiments.autoresearch.methods.baselines import K_OUT, distinct_rows, out_len
from experiments.autoresearch.methods.cooc import _top, _train


def _ordered_seeds(e, store):
    """Seed catalog rows in playlist order (seed_rows() is an unordered set)."""
    return np.asarray([store.row_of[i] for i in e.seed_ids if i in store.row_of], dtype=np.int64)


def _weights(n, rho):
    w = np.arange(1, n + 1, dtype="float32") ** rho
    return w / w.sum()


def _finish(sc, s, store):
    if sc is None:
        return None
    sc[s] = 0
    return sc if sc.any() else None


def _playlist_vec(XT, s, w):
    return np.asarray(XT[s].T @ w, dtype="float32").ravel()   # weighted seed overlap per playlist


def knn_scores(store, s, alpha, gamma, rho):
    X, XT, lens, occ = _train(store)
    u = _playlist_vec(XT, s, _weights(len(s), rho))
    if not u.any():
        return None
    sc = (sp.csr_matrix(u / lens ** gamma) @ X).toarray().ravel() / occ ** alpha
    return _finish(sc, s, store)


def rp3_scores(store, s, beta, rho):
    """Item->playlist->item walk: seeds spread 1/occ_i to playlists, playlists 1/len to items."""
    X, XT, lens, occ = _train(store)
    u = _playlist_vec(XT, s, _weights(len(s), rho) / occ[s])
    if not u.any():
        return None
    sc = (sp.csr_matrix(u / lens) @ X).toarray().ravel() / occ ** beta
    return _finish(sc, s, store)


def pknn_scores(store, s, K, p, rho):
    """Aggregate tracks of the top-K playlists by cosine to the seed set, weighted sim^p."""
    X, XT, lens, occ = _train(store)
    u = _playlist_vec(XT, s, _weights(len(s), rho))
    if not u.any():
        return None
    sim = u / np.sqrt(lens)
    K = min(K, int((sim > 0).sum()))
    top = np.argpartition(-sim, K - 1)[:K]
    wt = np.zeros_like(sim)
    wt[top] = sim[top] ** p
    sc = (sp.csr_matrix(wt) @ X).toarray().ravel()
    return _finish(sc, s, store)


def _run(fn):
    def method(examples, store, cfg, ctx):
        k_out, out = cfg.get("k_out", K_OUT), {}
        for e in examples:
            s, n = _ordered_seeds(e, store), None
            n = out_len(e, k_out)
            sc = fn(store, s, cfg) if len(s) else None
            out[e.example_id] = [] if sc is None else distinct_rows(_top(sc, store, n * 3), store, e, n)
        return out
    return method


item_knn_pos = _run(lambda st, s, c: knn_scores(st, s, c.get("alpha", 0.3), c.get("gamma", 0.5), c.get("rho", 0.0)))
rp3beta = _run(lambda st, s, c: rp3_scores(st, s, c.get("beta", 0.5), c.get("rho", 0.0)))
playlist_knn = _run(lambda st, s, c: pknn_scores(st, s, c.get("K", 500), c.get("p", 1), c.get("rho", 0.0)))
