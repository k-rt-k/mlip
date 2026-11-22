"""Copy of ar/exp-title:experiments/autoresearch/methods/title.py (MPD prompt mode: the prompt is the
playlist title).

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
    """Train playlists grouped by normalised title, plus a lazy char n-gram TF-IDF over unique titles."""

    def __init__(self, store):
        self.tm = load_train_matrix(store.ids)
        norm = np.array([normalize(t) for t in self.tm.titles], dtype=object)
        self.uniq, inv = np.unique(norm, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        self.members = order                                   # playlist rows grouped by title id
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(self.uniq)))])
        self.tid = {u: i for i, u in enumerate(self.uniq) if u}
        self._tfidf = None

    def playlists(self, title_id: int) -> np.ndarray:
        return self.members[self.indptr[title_id]:self.indptr[title_id + 1]]

    def tfidf(self):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                  dtype=np.float32, min_df=2)
            self._tfidf = (vec, vec.fit_transform(self.uniq).tocsr())
        return self._tfidf

    def neighbours(self, norm_titles: list[str], m: int, p: float) -> sp.csr_matrix:
        """(n_queries x n_playlists) weights: sim^p on playlists of the top-m similar train titles."""
        vec, T = self.tfidf()
        Tt, rows, cols, vals = T.T.tocsc(), [], [], []
        for s in range(0, len(norm_titles), 32):
            sims = (vec.transform(norm_titles[s:s + 32]) @ Tt).toarray()
            for i, row in enumerate(sims):
                top = np.argpartition(-row, m)[:m] if len(row) > m else np.arange(len(row))
                for u in top[row[top] > 0]:
                    pl = self.playlists(u)
                    rows += [s + i] * len(pl); cols += pl.tolist(); vals += [row[u] ** p] * len(pl)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(norm_titles), len(self.tm.titles)),
                             dtype=np.float32)


def _index(store) -> TitleIndex:
    hit = _CACHE.get("idx")
    if hit is None or hit[0] is not store:
        _CACHE["idx"] = hit = (store, TitleIndex(store))
    return hit[1]


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest positive scores, best first (ties to the lower row)."""
    pos = np.flatnonzero(scores > 0)
    if len(pos) > k:
        pos = pos[np.argpartition(-scores[pos], k)[:k]]
    return pos[np.lexsort((pos, -scores[pos]))]


def title_scores(examples, store, cfg) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{example_id: (rows, scores)} best first; exact match, else TF-IDF neighbours, else popular."""
    idx = _index(store)
    alpha, m, p = cfg.get("alpha", 0.0), cfg.get("m", 20), cfg.get("p", 1.0)
    norms = {e.example_id: normalize(e.prompt) for e in examples if e.prompt is not None}
    damp = np.maximum(store.occurrences, 1).astype("float64") ** -alpha
    X, W_rows, miss = idx.tm.X, {}, []
    for eid, n in norms.items():
        t = idx.tid.get(n)
        if t is None:
            miss.append(eid)
        else:
            W_rows[eid] = sp.csr_matrix((np.ones(len(idx.playlists(t)), "float32"),
                                         (np.zeros(len(idx.playlists(t)), int), idx.playlists(t))),
                                        shape=(1, X.shape[0]))
    if miss and not cfg.get("exact_only"):
        W = idx.neighbours([norms[e] for e in miss], m, p)
        for i, eid in enumerate(miss):
            if W[i].nnz:
                W_rows[eid] = W[i]
    pop = _top(store.occurrences.astype("float64"), POOL + 100)
    out, k = {}, POOL + 100
    for eid in norms:
        if eid in W_rows:
            s = np.asarray((W_rows[eid] @ X).todense()).ravel() * damp
            rows = _top(s, k)
            out[eid] = (rows, s[rows], eid in miss)
        else:
            out[eid] = (pop, store.occurrences[pop].astype("float64"), None)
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
    sc = title_scores(examples, store, cfg)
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


def title_clap(examples, store, cfg, ctx):
    """lam * rank-normalised title score + (1-lam) * rank-normalised CLAP over the union of top 500.
    Titles that fell back to popularity use CLAP alone."""
    lam = cfg.get("lam", 0.8)
    k_out = cfg.get("k_out", K_OUT)
    sc = title_scores(examples, store, cfg)
    q = template_queries(examples, ctx, cfg.get("template", "raw"))
    clap = _search(q, examples, store, ctx, POOL)
    res = {}
    for e in examples:
        eid = e.example_id
        tr = sc[eid] if eid in sc else None
        t = _rank_norm(tr[0], POOL) if tr is not None and tr[2] is not None else {}
        c = _rank_norm(np.asarray([r for r in clap.get(eid, []) if r >= 0]), POOL)
        merged = {r: lam * t.get(r, 0.0) + (1 - lam) * c.get(r, 0.0) for r in set(t) | set(c)} if t else c
        order = sorted(merged, key=lambda r: (-merged[r], r))
        pop = _top(store.occurrences.astype("float64"), 2000)
        res[eid] = distinct_rows(order + list(pop), store, e, out_len(e, k_out))
    return res
