"""Title-conditioned retrieval for MPD prompt mode (the prompt is the playlist title).

title_match: exact normalised-title lookup in train playlists, TF-IDF char n-gram neighbours for
unseen titles, popularity as last resort. clap_template: CLAP text with prompt templates.
title_clap: rank-normalised blend of the two. Indices are fit on train titles only.
"""
import re
import unicodedata

import numpy as np
import scipy.sparse as sp

from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.methods.baselines import (
    _rank_by, _search, distinct_rows, out_len, K_OUT)

TEMPLATES = {"raw": "{t}", "playlist": "a playlist of {t} music", "songs": "{t} songs",
             "music_for": "music for {t}"}
POOL = 500       # candidates per source in the blend
_CACHE: dict = {}


def normalize(title: str) -> str:
    """Lowercase, drop emoji/punctuation (keep letters/digits), collapse whitespace; if nothing
    is left (emoji-only title) keep the raw symbols so those titles still match each other."""
    t = unicodedata.normalize("NFKC", title).lower()
    clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]|_", " ", t)).strip()
    return clean or re.sub(r"\s+", "", t)   # emoji-only titles keep their symbols


class TitleIndex:
    """Train playlists grouped by normalised title, plus a lazy char n-gram TF-IDF over unique titles.

    Titles whose `title_buckets.bucket` is in `exclude_buckets` are unreachable (no exact lookup, not
    in the TF-IDF fit); `X` and playlist membership are unchanged."""

    def __init__(self, store, exclude_buckets=frozenset()):
        self.tm = load_train_matrix(store.ids)
        norm = np.array([normalize(t) for t in self.tm.titles], dtype=object)
        self.uniq, inv = np.unique(norm, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        self.members = order                                   # playlist rows grouped by title id
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(self.uniq)))])
        self.exclude_buckets = frozenset(exclude_buckets)
        self.excluded = self._excluded_ids()
        gone = set(self.excluded.tolist())
        self.tid = {u: i for i, u in enumerate(self.uniq) if u and i not in gone}
        self.keep = np.setdiff1d(np.arange(len(self.uniq)), self.excluded)   # TF-IDF row -> title id
        self.n_excluded = len(self.excluded)
        self._tfidf = None
        self._sem: dict = {}

    def _excluded_ids(self) -> np.ndarray:
        if not self.exclude_buckets:
            return np.zeros(0, dtype=np.int64)
        from experiments.autoresearch.title_buckets import bucket   # lazy: it imports normalize
        return np.asarray([i for i, u in enumerate(self.uniq) if bucket(u) in self.exclude_buckets],
                          dtype=np.int64)

    def reachable_excluded(self) -> int:
        """Excluded titles still reachable by exact lookup or TF-IDF (must be 0)."""
        gone = set(self.excluded.tolist())
        return len(gone & (set(self.tid.values()) | set(self.keep.tolist())))

    def playlists(self, title_id: int) -> np.ndarray:
        return self.members[self.indptr[title_id]:self.indptr[title_id + 1]]

    def tfidf(self):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                  dtype=np.float32, min_df=2)
            self._tfidf = (vec, vec.fit_transform(self.uniq[self.keep]).tocsr())
        return self._tfidf

    def semantic(self, ctx, min_count: int):
        """(unit-norm CLAP text matrix, title ids) of kept titles with >= min_count playlists; cached."""
        hit = self._sem.get(min_count)
        if hit is None:
            cnt = np.diff(self.indptr)[self.keep]
            ids = self.keep[(cnt >= min_count) & (self.uniq[self.keep] != "")]
            M = ctx.text_vectors([str(u) for u in self.uniq[ids]]).astype("float32")
            self._sem[min_count] = hit = (M, ids)
        return hit

    def semantic_top(self, norm_titles, qvecs, ctx, m, min_count, min_cos=0.0, dup=None):
        """Per query (title ids, cosines) of the top-m semantic titles, best first, cosine > 0 and
        >= min_cos. With `dup`, titles whose TF-IDF cosine to the query is >= dup are banned."""
        M, ids = self.semantic(ctx, min_count)
        pos = np.searchsorted(self.keep, ids)            # title id -> TF-IDF column
        out = []
        for s in range(0, len(norm_titles), 128):
            S = np.asarray(qvecs[s:s + 128], dtype="float32") @ M.T
            if dup is not None and len(ids):
                vec, T = self.tfidf()
                S[(vec.transform(norm_titles[s:s + 128]) @ T.T).tocsc()[:, pos].toarray() >= dup] = -1
            for row in S:
                top = np.argpartition(-row, m)[:m] if len(row) > m else np.arange(len(row))
                top = top[(row[top] > 0) & (row[top] >= min_cos)]
                top = top[np.argsort(-row[top], kind="stable")]
                out.append((ids[top], row[top].astype("float64")))
        return out

    def semantic_neighbours(self, norm_titles, qvecs, ctx, m, p, min_count, min_cos=0.0, dup=None):
        """Like `neighbours` but by CLAP text cosine: (weights, best cosine or None per query)."""
        rows, cols, vals, best = [], [], [], []
        for i, (tids, cos) in enumerate(self.semantic_top(norm_titles, qvecs, ctx, m, min_count,
                                                          min_cos, dup)):
            best.append(float(cos[0]) if len(cos) else None)
            for t, c in zip(tids, cos):
                pl = self.playlists(t)
                rows += [i] * len(pl); cols += pl.tolist(); vals += [c ** p] * len(pl)
        W = sp.csr_matrix((vals, (rows, cols)), shape=(len(norm_titles), len(self.tm.titles)),
                          dtype=np.float32)
        return W, best

    def best_sim(self, norm_titles: list[str], max_sim=None) -> np.ndarray:
        """Best TF-IDF cosine per query; with `max_sim`, titles at or above it are ignored."""
        vec, T = self.tfidf()
        if max_sim is None:
            return (vec.transform(norm_titles) @ T.T).max(axis=1).toarray().ravel()
        Tt, out = T.T.tocsc(), []
        for s in range(0, len(norm_titles), 32):
            sims = (vec.transform(norm_titles[s:s + 32]) @ Tt).toarray()
            sims[sims >= max_sim] = 0
            out.append(sims.max(axis=1) if sims.shape[1] else np.zeros(len(sims), "float32"))
        return np.concatenate(out) if out else np.zeros(0, "float32")

    def neighbours(self, norm_titles: list[str], m: int, p: float, max_sim=None, return_best=False):
        """(n_queries x n_playlists) weights: sim^p on playlists of the top-m similar train titles.
        `max_sim` drops titles with cosine >= it first; `return_best` also gives the best kept cosine."""
        vec, T = self.tfidf()
        Tt, rows, cols, vals, best = T.T.tocsc(), [], [], [], []
        for s in range(0, len(norm_titles), 32):
            sims = (vec.transform(norm_titles[s:s + 32]) @ Tt).toarray()
            if max_sim is not None:
                sims[sims >= max_sim] = 0
            for i, row in enumerate(sims):
                top = np.argpartition(-row, m)[:m] if len(row) > m else np.arange(len(row))
                top = top[row[top] > 0]
                best.append(float(row[top].max()) if len(top) else None)
                for u in top:
                    pl = self.playlists(self.keep[u])
                    rows += [s + i] * len(pl); cols += pl.tolist(); vals += [row[u] ** p] * len(pl)
        W = sp.csr_matrix((vals, (rows, cols)), shape=(len(norm_titles), len(self.tm.titles)),
                          dtype=np.float32)
        return (W, best) if return_best else W


def _index(store, exclude_buckets=frozenset()) -> TitleIndex:
    """Cached per (store identity, excluded buckets)."""
    key = ("idx", frozenset(exclude_buckets))
    hit = _CACHE.get(key)
    if hit is None or hit[0] is not store:
        _CACHE[key] = hit = (store, TitleIndex(store, key[1]))
    return hit[1]


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest positive scores, best first (ties to the lower row)."""
    pos = np.flatnonzero(scores > 0)
    if len(pos) > k:
        pos = pos[np.argpartition(-scores[pos], k)[:k]]
    return pos[np.lexsort((pos, -scores[pos]))]


def _unit_rows(W):
    """Scale each row of a sparse matrix to max 1."""
    mx = np.asarray(W.max(axis=1).todense()).ravel()
    return sp.diags(np.where(mx > 0, 1 / np.maximum(mx, 1e-12), 0).astype("float32")) @ W


def semantic_queries(norm_titles, ctx):
    """CLAP text vectors of normalised request titles (raw text when normalisation empties it)."""
    return ctx.text_vectors(list(norm_titles)).astype("float32")


def title_match_mode(cfg) -> str:
    mode = cfg.get("title_match", "tfidf")
    if mode not in ("tfidf", "clap", "union"):
        raise ValueError(f"unknown title_match {mode!r}")
    return mode


def _ctx_kw(cfg, ctx) -> dict:
    """`ctx` for title_scores only when the semantic matcher needs it."""
    return {} if title_match_mode(cfg) == "tfidf" else {"ctx": ctx}


def _neighbour_weights(idx, mode, norms, prompts, cfg, ctx):
    """(weights, best sims) for non-exact requests by the TF-IDF and/or semantic matcher."""
    dup, m, p = cfg.get("dup_sim"), cfg.get("m", 20), cfg.get("p", 1.0)
    parts = []
    if mode in ("tfidf", "union"):
        parts.append(idx.neighbours(norms, m, p, max_sim=dup, return_best=True))
    if mode in ("clap", "union"):
        q = semantic_queries([n or t for n, t in zip(norms, prompts)], ctx)
        parts.append(idx.semantic_neighbours(norms, q, ctx, m, cfg.get("clap_p", p),
                                             cfg.get("clap_min_count", 2),
                                             cfg.get("title_min_clap", 0.0), dup))
    if len(parts) == 1:
        return parts[0]
    (Wt, bt), (Wc, bc) = parts
    best = [max((x for x in (a, b) if x is not None), default=None) for a, b in zip(bt, bc)]
    return _unit_rows(Wt) + _unit_rows(Wc), best


def title_scores(examples, store, cfg, ctx=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{example_id: (rows, scores, is_tfidf, sim)} best first; exact match (sim 1.0), else neighbours
    (sim = best cosine), else popular (None, None). cfg `exclude_buckets` hides title buckets;
    `dup_sim` disables exact lookup and drops titles with cosine >= it. `title_match` picks the
    neighbour matcher: tfidf (default), clap (CLAP text cosine >= `title_min_clap`, weight cos**clap_p,
    titles with >= `clap_min_count` playlists; needs `ctx`) or union (both, each row scaled to max 1)."""
    mode = title_match_mode(cfg)
    if mode != "tfidf" and ctx is None:
        raise ValueError(f"title_match {mode!r} needs ctx (CLAP text vectors)")
    idx = _index(store, frozenset(cfg.get("exclude_buckets", ())))
    dup = cfg.get("dup_sim")
    alpha, m, p = cfg.get("alpha", 0.0), cfg.get("m", 20), cfg.get("p", 1.0)
    norms = {e.example_id: normalize(e.prompt) for e in examples if e.prompt is not None}
    prompts = {e.example_id: e.prompt for e in examples if e.prompt is not None}
    damp = np.maximum(store.occurrences, 1).astype("float64") ** -alpha
    X, W_rows, miss, sims = idx.tm.X, {}, [], {}
    for eid, n in norms.items():
        t = None if dup is not None else idx.tid.get(n)
        if t is None:
            miss.append(eid)
        else:
            W_rows[eid] = sp.csr_matrix((np.ones(len(idx.playlists(t)), "float32"),
                                         (np.zeros(len(idx.playlists(t)), int), idx.playlists(t))),
                                        shape=(1, X.shape[0]))
    if miss and not cfg.get("exact_only"):
        W, best = _neighbour_weights(idx, mode, [norms[e] for e in miss],
                                     [prompts[e] for e in miss], cfg, ctx)
        for i, eid in enumerate(miss):
            if W[i].nnz:
                W_rows[eid] = W[i]
                sims[eid] = best[i]
    pop = _top(store.occurrences.astype("float64"), POOL + 100)
    out, k = {}, POOL + 100
    for eid in norms:
        if eid in W_rows:
            s = np.asarray((W_rows[eid] @ X).todense()).ravel() * damp
            rows = _top(s, k)
            out[eid] = (rows, s[rows], eid in miss, sims.get(eid, 1.0))
        else:
            out[eid] = (pop, store.occurrences[pop].astype("float64"), None, None)
    return out


def _rank(examples, store, cfg, scored) -> dict[str, list[int]]:
    k_out = cfg.get("k_out", K_OUT)
    pop = _top(store.occurrences.astype("float64"), 2000)
    res = {}
    for e in examples:
        rows = scored[e.example_id][0] if e.example_id in scored else []
        res[e.example_id] = distinct_rows(list(rows) + list(pop), store, e, out_len(e, k_out))
    return res


def title_match(examples, store, cfg, ctx):
    """Rank by (aggregated, optionally occ^-alpha damped) track counts of same/similar-titled playlists."""
    sc = title_scores(examples, store, cfg, **_ctx_kw(cfg, ctx))
    return _rank(examples, store, cfg, {k: (v[0], v[1]) for k, v in sc.items()})


def template_queries(examples, ctx, template: str) -> dict[str, np.ndarray]:
    ex = [e for e in examples if e.prompt is not None]
    names = list(TEMPLATES) if template == "mean" else [template]
    vecs = [ctx.text_vectors([TEMPLATES[n].format(t=e.prompt) for e in ex]) for n in names]
    mean = np.mean(vecs, axis=0)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    return {e.example_id: v.astype("float32") for e, v in zip(ex, mean)}


def clap_template(examples, store, cfg, ctx):
    """CLAP text retrieval with a template ('raw', 'playlist', 'songs', 'music_for', or 'mean')."""
    return _rank_by(template_queries(examples, ctx, cfg.get("template", "raw")), examples, store, cfg, ctx)


def _rank_norm(rows: np.ndarray, n: int) -> dict[int, float]:
    return {int(r): 1 - i / n for i, r in enumerate(rows[:n])}


def _clap_queries(examples, store, cfg, ctx):
    """CLAP-side queries: raw template text, or the trained adapter's (cfg['adapter_checkpoint'])."""
    kind = cfg.get("clap_query", "raw")
    if kind == "raw":
        return template_queries(examples, ctx, cfg.get("template", "raw"))
    if kind != "adapter":
        raise ValueError(f"unknown clap_query {kind!r}")
    if not cfg.get("adapter_checkpoint"):
        raise ValueError("clap_query 'adapter' needs title.adapter_checkpoint")
    from experiments.autoresearch.methods import adapter   # lazy: adapter imports title
    return adapter.adapter_queries(examples, store, {"checkpoint": cfg["adapter_checkpoint"]}, ctx)


def title_clap(examples, store, cfg, ctx):
    """lam * rank-normalised title score + (1-lam) * rank-normalised CLAP over the union of top 500.
    Titles that fell back to popularity use CLAP alone.
    Options: clap_query raw|adapter (+adapter_checkpoint); lam_mode fixed|sim (lam scaled by match sim)."""
    lam = cfg.get("lam", 0.8)
    k_out = cfg.get("k_out", K_OUT)
    mode = cfg.get("lam_mode", "fixed")
    if mode not in ("fixed", "sim"):
        raise ValueError(f"unknown lam_mode {mode!r}")
    sc = title_scores(examples, store, cfg, **_ctx_kw(cfg, ctx))
    q = _clap_queries(examples, store, cfg, ctx)
    clap = _search(q, examples, store, ctx, POOL)
    res = {}
    for e in examples:
        eid = e.example_id
        tr = sc[eid] if eid in sc else None
        t = _rank_norm(tr[0], POOL) if tr is not None and tr[2] is not None else {}
        c = _rank_norm(np.asarray([r for r in clap.get(eid, []) if r >= 0]), POOL)
        w = lam
        if mode == "sim" and tr is not None and tr[3] is not None:
            w = lam * min(max(float(tr[3]), 0.0), 1.0)     # weaker title match -> less title weight
        merged = {r: w * t.get(r, 0.0) + (1 - w) * c.get(r, 0.0) for r in set(t) | set(c)} if t else c
        order = sorted(merged, key=lambda r: (-merged[r], r))
        pop = _top(store.occurrences.astype("float64"), 2000)
        res[eid] = distinct_rows(order + list(pop), store, e, out_len(e, k_out))
    return res
