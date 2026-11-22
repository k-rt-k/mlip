"""Fuse title retrieval with item-kNN co-occurrence (both mode: seeds + prompt-as-title).

cooc_title: score = norm(cooc) + w * norm(title) over the union of both top-`cand_k` lists;
  norm = 'max' (divide by max) or 'rrf' (1/(60+rank)); `w5`/`w20` override `w` per n_seeds slice.
title_seeds: title_match's top-M tracks join the seeds as extra seeds of weight `v`.
Examples without a usable title (popularity fallback) or without co-occurrence degrade to the other source.
"""
import numpy as np
import scipy.sparse as sp

from experiments.autoresearch.methods.baselines import K_OUT, distinct_rows, out_len, seed_rows
from experiments.autoresearch.methods.cooc import _top, _train, cooc_scores
from experiments.autoresearch.methods.title import title_scores


def _norm(scores: np.ndarray, how: str) -> np.ndarray:
    """Scores best-first (descending) -> comparable weights."""
    if how == "rrf":
        return 1.0 / (60 + np.arange(1, len(scores) + 1))
    return scores / max(scores[0], 1e-12) if len(scores) else scores


def _weight(e, cfg) -> float:
    return cfg.get(f"w{e.meta.get('n_seeds')}", cfg.get("w", 0.5))


def cooc_title(examples, store, cfg, ctx):
    k_out, ck, how = cfg.get("k_out", K_OUT), cfg.get("cand_k", 500), cfg.get("norm", "max")
    tsc = title_scores(examples, store, cfg)
    out = {}
    for e in examples:
        sc = cooc_scores(store, seed_rows(e, store), cfg.get("alpha", 0.0), cfg.get("gamma", 0.0))
        tr = tsc.get(e.example_id)
        use_t = tr is not None and tr[2] is not None
        total: dict[int, float] = {}
        if sc is not None:
            rows = _top(sc, store, ck)
            for r, v in zip(rows, _norm(sc[rows], how)):
                total[int(r)] = float(v)
        if use_t:
            w, ex_seeds = _weight(e, cfg), seed_rows(e, store)
            keep = [i for i, r in enumerate(tr[0]) if r not in ex_seeds][:ck]
            rows, ts = tr[0][keep], tr[1][keep]
            for r, v in zip(rows, _norm(ts, how)):
                total[int(r)] = total.get(int(r), 0.0) + (w if sc is not None else 1.0) * float(v)
        order = sorted(total, key=lambda r: (-total[r], -store.occurrences[r], r))
        out[e.example_id] = distinct_rows(order, store, e, out_len(e, k_out))
    return out


def title_seeds(examples, store, cfg, ctx):
    """item_knn where title_match's top-M tracks are extra seeds with weight v."""
    k_out, M, v = cfg.get("k_out", K_OUT), cfg.get("M", 5), cfg.get("v", 0.5)
    alpha, gamma = cfg.get("alpha", 0.0), cfg.get("gamma", 0.0)
    X, XT, lens, occ = _train(store)
    tsc = title_scores(examples, store, cfg)
    out = {}
    for e in examples:
        n, s = out_len(e, k_out), seed_rows(e, store)
        tr = tsc.get(e.example_id)
        trows = np.asarray([r for r in tr[0] if r not in s][:M], dtype=np.int64) \
            if tr is not None and tr[2] is not None else np.zeros(0, dtype=np.int64)
        u = np.zeros(X.shape[0], "float32")
        if s:
            u += np.asarray(XT[np.fromiter(s, np.int64)].sum(axis=0), "float32").ravel()
        if len(trows):
            u += v * np.asarray(XT[trows].sum(axis=0), "float32").ravel()
        if not u.any():
            out[e.example_id] = []
            continue
        if gamma:
            u = u / lens ** gamma
        sc = (sp.csr_matrix(u) @ X).toarray().ravel()
        if alpha:
            sc = sc / occ ** alpha
        sc[list(s)] = 0
        out[e.example_id] = distinct_rows(_top(sc, store, n * 3), store, e, n)
    return out
