"""Reference methods: CLAP text, seed centroid, and the deployed text/seed fusion.

Protocol: fn(examples, store, cfg, ctx) -> {example_id: ranked catalog rows}. Examples arrive
mode-masked (`evaluation.examples.mask_inputs`). Each method excludes any seed catalog rows it is
given and returns up to `k_out + n_seeds` rows with distinct, non-seed keys: in prompt mode seed
keys are hidden from the method, and the scorer drops them before taking the top `k_out`.
"""
import numpy as np

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example

K_OUT = 50
FETCH_SLACK = 50     # extra candidates so duplicate-key rows do not shorten the list
CANDIDATE_K = 100    # evaluation_app Catalog.shortlist default
TEXT_WEIGHT = 0.8


def seed_rows(ex: Example, store: CatalogStore) -> set[int]:
    return {store.row_of[i] for i in ex.seed_ids if i in store.row_of}


def distinct_rows(rows, store: CatalogStore, ex: Example, k: int) -> list[int]:
    """First k valid rows whose recording keys are new and not seeds."""
    seen, out = set(ex.seed_keys), []
    for r in rows:
        r = int(r)
        if r < 0 or store.keys[r] in seen:
            continue
        seen.add(store.keys[r])
        out.append(r)
        if len(out) == k:
            break
    return out


def out_len(ex: Example, k_out: int) -> int:
    """Rows to return so `k_out` survive the scorer's seed-key drop (seeds may be masked)."""
    return k_out + int(ex.meta.get("n_seeds") or 0)


def centroid(vectors: np.ndarray) -> np.ndarray | None:
    """Normalised mean, or None when there are no vectors or they cancel out."""
    if len(vectors) == 0:
        return None
    mean = np.asarray(vectors, "float64").mean(axis=0)
    norm = np.linalg.norm(mean)
    return (mean / norm).astype("float32") if norm > 0 else None


def _search(queries: dict[str, np.ndarray], examples, store, ctx, k) -> dict[str, np.ndarray]:
    """Batched exact search for the examples that have a query, excluding their seed rows."""
    todo = [e for e in examples if e.example_id in queries]
    if not todo:
        return {}
    q = np.stack([queries[e.example_id] for e in todo]).astype("float32")
    _, rows = ctx.ranker.search(q, min(k, len(store.ids)), exclude=[seed_rows(e, store) for e in todo])
    return {e.example_id: rows[i] for i, e in enumerate(todo)}


def _rank_by(queries, examples, store, cfg, ctx) -> dict[str, list[int]]:
    k_out = cfg.get("k_out", K_OUT)
    fetch = max((out_len(e, k_out) for e in examples), default=k_out) + cfg.get("fetch_slack", FETCH_SLACK)
    found = _search(queries, examples, store, ctx, fetch)
    return {e.example_id: distinct_rows(found.get(e.example_id, []), store, e, out_len(e, k_out))
            for e in examples}


def _text_queries(examples, ctx) -> dict[str, np.ndarray]:
    with_text = [e for e in examples if e.prompt is not None]
    if not with_text:
        return {}
    vecs = ctx.text_vectors([e.prompt for e in with_text])
    return {e.example_id: v for e, v in zip(with_text, vecs)}


def clap_text(examples: list[Example], store: CatalogStore, cfg: dict, ctx) -> dict[str, list[int]]:
    """Rank by the CLAP prompt vector; examples without a prompt get an empty list."""
    return _rank_by(_text_queries(examples, ctx), examples, store, cfg, ctx)


def seed_centroid(examples: list[Example], store: CatalogStore, cfg: dict, ctx) -> dict[str, list[int]]:
    """Rank by the normalised mean of the seed vectors (direct CLAP first, then catalog rows)."""
    queries = {}
    for e in examples:
        c = centroid(ctx.seed_vectors(e))
        if c is not None:
            queries[e.example_id] = c
    return _rank_by(queries, examples, store, cfg, ctx)


def deployed_fusion(examples: list[Example], store: CatalogStore, cfg: dict, ctx) -> dict[str, list[int]]:
    """Mirror of evaluation_app Catalog.shortlist: top candidate_k by text (or centroid without
    text), then rerank by w*text + (1-w)*centroid when both exist; ties go to the lower row."""
    k_out, w = cfg.get("k_out", K_OUT), cfg.get("text_weight", TEXT_WEIGHT)
    text = _text_queries(examples, ctx)
    cents = {e.example_id: centroid(ctx.seed_vectors(e)) for e in examples}
    first = {i: (text[i] if i in text else c) for i, c in cents.items() if i in text or c is not None}
    cands = _search(first, examples, store, ctx, cfg.get("candidate_k", CANDIDATE_K))
    out = {}
    for e in examples:
        rows = np.asarray([r for r in cands.get(e.example_id, []) if r >= 0], dtype=np.int64)
        if len(rows) == 0:
            out[e.example_id] = []
            continue
        vecs = store.vectors[rows]
        t, c = text.get(e.example_id), cents[e.example_id]
        if t is not None and c is not None:
            scores = w * (vecs @ t) + (1 - w) * (vecs @ c)
        else:
            scores = vecs @ (t if t is not None else c)
        order = np.lexsort((rows, -scores))
        out[e.example_id] = distinct_rows(rows[order], store, e, out_len(e, k_out))
    return out
