"""Popularity experiments: global-popular floor, popularity rerank, Plackett-Luce sampling.

cfg: `query` (text | centroid | fusion; fusion blends with `text_weight`), `candidate_k`, `beta`
(weight on log1p(train occurrences) added to the z-scored similarity), `pop_floor`, `artist_cap`,
and for pop_sample `top_n` / `tau`. Popularity is `store.occurrences` (train-only).
"""
import numpy as np

from experiments.autoresearch.methods.baselines import (
    K_OUT, TEXT_WEIGHT, _text_queries, centroid, distinct_rows, out_len, seed_rows)


def popular(examples, store, cfg, ctx):
    """Global top tracks by train occurrence (ties: lower row); ignores the inputs."""
    order = np.lexsort((np.arange(len(store.occurrences)), -store.occurrences))
    pool = order[: cfg.get("k_out", K_OUT) + 400]
    out = {}
    for e in examples:
        banned = seed_rows(e, store)
        out[e.example_id] = distinct_rows([r for r in pool if r not in banned], store, e,
                                          out_len(e, cfg.get("k_out", K_OUT)))
    return out


def _queries(examples, cfg, ctx) -> dict[str, np.ndarray]:
    kind, w = cfg["query"], cfg.get("text_weight", TEXT_WEIGHT)
    text = _text_queries(examples, ctx) if kind in ("text", "fusion") else {}
    out = {}
    for e in examples:
        c = centroid(ctx.seed_vectors(e)) if kind in ("centroid", "fusion") else None
        t = text.get(e.example_id)
        if kind == "fusion" and t is not None and c is not None:
            q = w * t + (1 - w) * c
        else:
            q = t if t is not None else c
        if q is not None:
            out[e.example_id] = (q / np.linalg.norm(q)).astype("float32") if kind == "fusion" else q
    return out


def _rerank(sims, rows, store, beta):
    """z-score sims within the candidate list, add beta*log1p(occ); best first (ties: lower row)."""
    z = (sims - sims.mean()) / (sims.std() or 1.0)
    score = z + beta * np.log1p(store.occurrences[rows])
    order = np.lexsort((rows, -score))
    return rows[order], score[order]


def _select(rows, store, ex, cfg, need):
    """Apply pop_floor and artist_cap in order; backfill from the skipped ones if short."""
    floor, cap = cfg.get("pop_floor", 0), cfg.get("artist_cap")
    keep, skipped = [], []
    counts: dict[str, int] = {}
    seen = set(ex.seed_keys)
    for r in rows:
        r = int(r)
        a = store.artists[r]
        ok = store.occurrences[r] >= floor and not (cap and a and counts.get(a, 0) >= cap)
        if ok and store.keys[r] not in seen:
            keep.append(r)
            seen.add(store.keys[r])
            counts[a] = counts.get(a, 0) + 1
        else:
            skipped.append(r)
        if len(keep) == need:
            return keep
    return keep + distinct_rows([r for r in skipped if store.keys[r] not in seen], store, ex, need - len(keep))


def _search(qs, examples, store, cfg, ctx):
    """(examples with a query, scores, rows): top `candidate_k` per query, seed rows excluded."""
    todo = [e for e in examples if e.example_id in qs]
    if not todo:
        return todo, [], []
    k = min(cfg.get("candidate_k", 200), len(store.ids))
    sc, rows = ctx.ranker.search(np.stack([qs[e.example_id] for e in todo]).astype("float32"), k,
                                 exclude=[seed_rows(e, store) for e in todo])
    return todo, sc, rows


def _candidates(examples, store, cfg, ctx):
    return _search(_queries(examples, cfg, ctx), examples, store, cfg, ctx)


def rerank_queries(qs: dict[str, np.ndarray], examples, store, cfg, ctx) -> dict[str, list[int]]:
    """pop_rerank for given query vectors (top `candidate_k`, z-sim + beta*log1p(occ), `_select`).
    Examples without a query get an empty list."""
    out = {e.example_id: [] for e in examples}
    todo, sc, rows = _search(qs, examples, store, cfg, ctx)
    for e, s, r in zip(todo, sc, rows):
        m = r >= 0
        rr, _ = _rerank(s[m].astype("float64"), r[m], store, cfg["beta"])
        out[e.example_id] = _select(rr, store, e, cfg, out_len(e, cfg.get("k_out", K_OUT)))
    return out


def pop_rerank(examples, store, cfg, ctx):
    return rerank_queries(_queries(examples, cfg, ctx), examples, store, cfg, ctx)


def pop_sample(examples, store, cfg, ctx):
    """Plackett-Luce order over the reranked top_n (Gumbel-top-k), z-scored scores / tau."""
    out = {e.example_id: [] for e in examples}
    todo, sc, rows = _candidates(examples, store, cfg, ctx)
    n, tau = cfg.get("top_n", 200), cfg.get("tau", 1.0)
    for e, s, r in zip(todo, sc, rows):
        m = r >= 0
        rr, score = _rerank(s[m].astype("float64"), r[m], store, cfg["beta"])
        rr, score = rr[:n], score[:n]
        z = (score - score.mean()) / (score.std() or 1.0)
        key = z / tau + ctx.rng.gumbel(size=len(z))
        order = rr[np.argsort(-key, kind="stable")]
        out[e.example_id] = _select(order, store, e, cfg, out_len(e, cfg.get("k_out", K_OUT)))
    return out
