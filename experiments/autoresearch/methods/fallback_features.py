"""Candidate stage and per-candidate features for the learned text-fallback reranker.

Shared by training (`train_fallback_rerank`) and serving. `candidates` reproduces the fixed fallback
order of `pop._rerank` (z-scored adapter similarity + beta*log1p(occ)) and keeps the top `cand`;
`features` describes each kept candidate. Every training-signal feature takes `drop`, the train-matrix
row of the example's own playlist: with `drop` set the features equal those computed on X with that
row deleted (leave-own-playlist-out); at serving time `drop=None`. All list-relative features are
relative to one example's candidates only.

Popularity is the train-matrix column count everywhere: training passes `occ_vector(tr, row)` and
serving `occ_vector(tr)` to `candidates` (store.occurrences also counts repeats within a playlist, so
it is not used here). Search has no seed exclusion in training or serving (prompt mode knows no
seeds); serving drops seed rows after reranking.
"""
import numpy as np

FEATURES = ["a_sim", "a_rank", "a_z", "c_sim", "log_occ", "occ_pct", "base", "base_rank",
            "artist_log_occ", "artist_n_top", "coh", "a_sim_rel", "coh_rel"]
FEATURE_SETS = {
    "v1": FEATURES,
    "no_coh": [f for f in FEATURES if f not in ("coh", "coh_rel")],
    "no_adapter": [f for f in FEATURES if f not in ("a_sim", "a_rank", "a_z", "a_sim_rel")],
    "no_artist": [f for f in FEATURES if not f.startswith("artist_")],
}
ARTIST_TOP, COH_TOP = 100, 20
_CACHE: dict = {}


def occ_vector(tr, drop=None) -> np.ndarray:
    """Train-matrix column counts for every catalog row, with row `drop` removed (training occ)."""
    out = tr.occ.copy()
    if drop is not None:
        out[tr.own(drop)] -= 1
    return out


def _order(score, rows) -> np.ndarray:
    """Indices best first by score, ties to the lower row (as pop._rerank)."""
    return np.lexsort((rows, -score))


def candidates(sims, rows, store, occ, beta=8.0, cand=1000):
    """Top `cand` of one adapter search result under the fixed fallback score.

    sims, rows: the full search list (rows >= 0); occ: per-catalog-row counts (`occ_vector(tr)` at
    serving, `occ_vector(tr, drop)` in training; `store.occurrences` gives pop._rerank's order).
    Returns (rows_top, base_score, z, sim, a_rank), all
    in fixed-score order: z is the similarity z-score within the full list, a_rank the 0-based rank
    by similarity in the full list (ties: lower row)."""
    sims = np.asarray(sims, "float64")
    rows = np.asarray(rows, np.int64)
    z = (sims - sims.mean()) / (sims.std() or 1.0)
    score = z + beta * np.log1p(occ[rows])
    a_rank = np.empty(len(rows), np.int64)
    a_rank[_order(sims, rows)] = np.arange(len(rows))
    keep = _order(score, rows)[:cand]
    return rows[keep], score[keep], z[keep], sims[keep], a_rank[keep]


def _artists(store, tr):
    """(artist id per catalog row, -1 for empty; train-matrix occ total per artist), cached."""
    hit = _CACHE.get("art")
    if hit is None or hit[0] is not store or hit[1] is not tr:
        names = np.asarray(store.artists, dtype=object)
        uniq, aid = np.unique(names, return_inverse=True)
        aid = aid.astype(np.int64)
        if len(uniq) and uniq[0] == "":
            aid -= 1                                  # "" sorts first -> id -1
        n = int(aid.max()) + 1 if len(aid) else 0
        ok = aid >= 0
        tot = np.bincount(aid[ok], weights=tr.occ[: len(aid)][ok], minlength=n)
        _CACHE["art"] = hit = (store, tr, aid, tot)
    return hit[2], hit[3]


def _rank_pct(x) -> np.ndarray:
    """Percentile (pos + 0.5) / n of x within the list (stable: ties keep list order)."""
    pos = np.empty(len(x))
    pos[np.argsort(x, kind="stable")] = np.arange(len(x))
    return (pos + 0.5) / max(len(x), 1)


def _count_of(values, a) -> np.ndarray:
    """Number of times each element of `a` occurs in `values`."""
    u, n = np.unique(values, return_counts=True)
    if not len(u):
        return np.zeros(len(a))
    i = np.searchsorted(u, a).clip(max=len(u) - 1)
    return np.where(u[i] == a, n[i], 0)


def _artist_cols(tr, store, rows, top, drop):
    """log1p(LOO artist occ total) and same-artist count among the `top` candidates (0 for no artist)."""
    aid, tot = _artists(store, tr)
    a = aid[rows]
    has = a >= 0
    total = np.where(has, tot[np.maximum(a, 0)], 0.0)
    if drop is not None:   # occ_loo subtracts 1 per own column, so per artist: own tracks of it
        total = total - np.where(has, _count_of(aid[tr.own(drop)], a), 0)
    n_top = np.where(has, _count_of(a[top], a), 0)
    return np.log1p(np.maximum(total, 0)), n_top


def _coherence(tr, rows, top, occ, drop):
    """Mean LOO co-occurrence cosine C_ij / sqrt(occ_i occ_j) with the `top` rows (excluding self)."""
    T = rows[top]
    C = (tr.XT[rows] @ tr.XT[T].T).toarray().astype("float64")
    if drop is not None:
        own = tr.own(drop)
        C -= np.outer(np.isin(rows, own), np.isin(T, own))
    den = np.sqrt(np.outer(occ, occ[top]))
    cos = np.divide(C, den, out=np.zeros_like(C), where=den > 0)
    self_ = rows[:, None] == T[None, :]
    cos[self_] = 0
    cnt = len(T) - self_.sum(axis=1)
    return np.divide(cos.sum(axis=1), cnt, out=np.zeros(len(rows)), where=cnt > 0)


def features(tr, store, text_vec, rows, z, sim, a_rank, *, beta=8.0, drop=None,
             artist_top=ARTIST_TOP, coh_top=COH_TOP) -> np.ndarray:
    """(len(rows) x len(FEATURES)) float32 for one example's candidates (from `candidates`).

    tr: ltr_features.Train; text_vec: the un-adapted CLAP text vector. `base` is recomputed with the
    leave-one-out train-matrix occ (z + beta*log1p(occ_loo)); it equals `candidates`' base_score when
    that was given `occ_vector(tr, drop)`."""
    rows = np.asarray(rows, np.int64)
    z, sim = np.asarray(z, "float64"), np.asarray(sim, "float64")
    occ = tr.occ_loo(rows, drop).astype("float64")
    base = z + beta * np.log1p(occ)
    order = _order(base, rows)
    base_rank = np.empty(len(rows))
    base_rank[order] = np.arange(len(rows))
    art_occ, art_top = _artist_cols(tr, store, rows, order[:artist_top], drop)
    coh = _coherence(tr, rows, order[:coh_top], occ, drop) if len(rows) else np.zeros(0)
    mx_sim = sim.max() if len(sim) else 0.0
    mx_coh = coh.max() if len(coh) else 0.0
    cols = {
        "a_sim": sim, "a_rank": a_rank, "a_z": z, "c_sim": store.vectors[rows] @ text_vec,
        "log_occ": np.log1p(occ), "occ_pct": _rank_pct(occ), "base": base, "base_rank": base_rank,
        "artist_log_occ": art_occ, "artist_n_top": art_top, "coh": coh,
        "a_sim_rel": sim / mx_sim if mx_sim > 0 else np.zeros(len(rows)),
        "coh_rel": coh / mx_coh if mx_coh > 0 else np.zeros(len(rows)),
    }
    return np.column_stack([np.asarray(cols[f], "float64") for f in FEATURES]).astype("float32")
