"""Cold-seed simulation: CLAP-bridged co-occurrence for seeds unseen in the MPD matrix.

A deterministic fraction `cold_frac` of each example's seed rows (md5 of cfg seed + row) is
treated as new music: methods may use ONLY its CLAP vector (`store.vectors[row]`), never its
co-occurrence column. Cold rows are still excluded from outputs (the scorer drops seed keys anyway).
Options: cold_frac, alpha, gamma (as item_knn), bridge_b, min_occ, q, lam, cand_k.
"""
import hashlib

import numpy as np
import scipy.sparse as sp

from experiments.autoresearch.methods.baselines import (
    K_OUT, _search, centroid, distinct_rows, out_len, seed_rows)
from experiments.autoresearch.methods.cooc import _rank_norm, _top, _train, cooc_scores


def split_cold(rows, cfg) -> tuple[list[int], list[int]]:
    """(warm, cold) seed rows; the cold ones are the round(frac*n) lowest md5(seed:row)."""
    rows = sorted(rows)
    h = lambda r: hashlib.md5(f"{cfg.get('seed', 0)}:{r}".encode()).hexdigest()
    n_cold = round(cfg.get("cold_frac", 1.0) * len(rows))
    cold = set(sorted(rows, key=h)[:n_cold])
    return [r for r in rows if r not in cold], sorted(cold)


def _finish(rows, store, ex, cfg):
    return distinct_rows(rows, store, ex, out_len(ex, cfg.get("k_out", K_OUT)))


def cold_item_knn(examples, store, cfg, ctx):
    """item_knn on warm seeds only (empty when every seed is cold)."""
    out = {}
    for e in examples:
        warm, _ = split_cold(seed_rows(e, store), cfg)
        sc = cooc_scores(store, warm, cfg.get("alpha", 0.0), cfg.get("gamma", 0.0))
        n = out_len(e, cfg.get("k_out", K_OUT))
        out[e.example_id] = [] if sc is None else _finish(_top(sc, store, n * 3), store, e, cfg)
    return out


def cold_seed_centroid(examples, store, cfg, ctx):
    """Seed CLAP centroid; CLAP vectors of cold seeds are allowed, so this is cold-invariant."""
    queries = {e.example_id: c for e in examples
               if (c := centroid(store.vectors[sorted(seed_rows(e, store))])) is not None}
    fetch = max((out_len(e, cfg.get("k_out", K_OUT)) for e in examples), default=0) + 50
    found = _search(queries, examples, store, ctx, fetch)
    return {e.example_id: _finish(found.get(e.example_id, []), store, e, cfg) for e in examples}


def cold_popular(examples, store, cfg, ctx):
    """Global train popularity (no seed information)."""
    order = np.lexsort((np.arange(len(store.occurrences)), -store.occurrences))[:2000]
    return {e.example_id: _finish(order, store, e, cfg) for e in examples}


def vector_proxies(items, ctx, cfg):
    """{example_id: {proxy row: weight}} from {example_id: (cold vectors (n, D), rows to exclude)}:
    per cold vector its top-B popular CLAP neighbours (occ >= min_occ), weight sim^q."""
    B, q = cfg.get("bridge_b", 20), cfg.get("q", 1)
    mask = ctx.store.occurrences >= cfg.get("min_occ", 10)
    qs, owner, excl = [], [], []
    for eid, (vecs, seeds) in items.items():
        for v in vecs:
            qs.append(v); owner.append(eid); excl.append(seeds)
    out = {eid: {} for eid in items}
    if qs:
        sims, rows = ctx.ranker.search(np.stack(qs).astype("float32"), B, exclude=excl, mask=mask)
        for eid, s, r in zip(owner, sims, rows):
            for sim, row in zip(s, r):
                if row >= 0 and np.isfinite(sim):
                    out[eid][int(row)] = out[eid].get(int(row), 0.0) + max(float(sim), 0.0) ** q
    return out


def proxies(examples, store, ctx, cfg):
    """{example_id: {proxy row: weight}} for the simulated-cold seeds (`cold_frac`).
    Only the seed's CLAP vector is used; all seed rows are excluded."""
    items = {}
    for e in examples:
        seeds = seed_rows(e, store)
        items[e.example_id] = (store.vectors[split_cold(seeds, cfg)[1]], seeds)
    return vector_proxies(items, ctx, cfg)


def bridged_scores(store, warm, prox, alpha, gamma):
    """Co-occurrence scores from warm seeds (weight 1) plus weighted proxy rows; seeds not zeroed."""
    X, XT, lens, occ = _train(store)
    w = {r: 1.0 for r in warm}
    for r, x in prox.items():
        w[r] = w.get(r, 0.0) + x
    if not w:
        return None
    rows = np.fromiter(w, dtype=np.int64)
    u = (sp.csr_matrix(np.fromiter(w.values(), "float32")) @ XT[rows]).toarray().ravel()
    if not u.any():
        return None
    if gamma:
        u = u / lens ** gamma
    sc = (sp.csr_matrix(u) @ X).toarray().ravel()
    return sc / occ ** alpha if alpha else sc


def _bridge_example(e, store, cfg, prox):
    seeds = seed_rows(e, store)
    warm, _ = split_cold(seeds, cfg)
    sc = bridged_scores(store, warm, prox, cfg.get("alpha", 0.0), cfg.get("gamma", 0.0))
    if sc is not None:
        sc[list(seeds)] = 0
    return sc


def bridge_knn(examples, store, cfg, ctx):
    """item_knn over warm seeds + CLAP-neighbour proxies of cold seeds."""
    prox, out = proxies(examples, store, ctx, cfg), {}
    for e in examples:
        sc = _bridge_example(e, store, cfg, prox[e.example_id])
        n = out_len(e, cfg.get("k_out", K_OUT))
        out[e.example_id] = [] if sc is None or not sc.any() else _finish(_top(sc, store, n * 3), store, e, cfg)
    return out


def bridge_hybrid(examples, store, cfg, ctx):
    """Rank-norm blend lam*bridge cooc + (1-lam)*seed-CLAP-centroid over the union of top-cand_k lists."""
    ck, lam, prox, out = cfg.get("cand_k", 500), cfg.get("lam", 0.97), proxies(examples, store, ctx, cfg), {}
    queries = {e.example_id: c for e in examples
               if (c := centroid(store.vectors[sorted(seed_rows(e, store))])) is not None}
    clap = _search(queries, examples, store, ctx, ck)
    for e in examples:
        sc, q = _bridge_example(e, store, cfg, prox[e.example_id]), queries.get(e.example_id)
        if sc is not None and not sc.any():
            sc = None
        c_rows = np.asarray([r for r in clap.get(e.example_id, []) if r >= 0], dtype=np.int64)
        k_rows = _top(sc, store, ck) if sc is not None else np.zeros(0, dtype=np.int64)
        rows = np.union1d(c_rows, k_rows)
        if len(rows) == 0:
            out[e.example_id] = []
            continue
        if sc is None or q is None:
            score = store.vectors[rows] @ q if sc is None else sc[rows]
        else:
            score = lam * _rank_norm(sc[rows]) + (1 - lam) * _rank_norm(store.vectors[rows] @ q)
        order = np.lexsort((rows, -store.occurrences[rows], -score))
        out[e.example_id] = _finish(rows[order], store, e, cfg)
    return out
