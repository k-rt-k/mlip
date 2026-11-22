"""Candidate generation and features for the learned reranker (`ltr`), shared by training and serving.

Every training-signal feature accepts `drop`: the train-matrix row of the playlist an example was
cut from. With `drop` set, the features equal those computed on X with that row deleted
(leave-own-playlist-out); at serving time `drop=None`. CLAP features use frozen catalog vectors.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from experiments.autoresearch.methods.title import TitleIndex, _index, _top, normalize

FEATURES = ["knn", "knn_rank", "knn_rel", "title", "title_rank", "title_frac", "title_exact",
            "title_n", "cent_sim", "cent_rank", "text_sim", "text_rank", "log_occ", "n_seeds",
            "artist_seeds", "cent_rel", "text_rel", "title_rel", "occ_pct", "artist_frac"]
SRC = {"knn": 1, "title": 2, "cent": 4, "text": 8}
_SEED_F = ["knn", "knn_rank", "knn_rel", "cent_sim", "cent_rank", "n_seeds", "artist_seeds"]
_TEXT_F = ["title", "title_rank", "title_frac", "title_exact", "title_n", "text_sim", "text_rank"]
_V1 = {"seeds": _SEED_F + ["log_occ"], "prompt": _TEXT_F + ["log_occ"], "both": FEATURES[:15]}
_V2 = {"seeds": ["cent_rel", "occ_pct", "artist_frac"], "prompt": ["text_rel", "title_rel", "occ_pct"]}
_V2["both"] = list(dict.fromkeys(_V2["seeds"] + _V2["prompt"]))
FEATURE_SETS = {1: _V1, 2: {m: _V1[m] + _V2[m] for m in _V1}}   # fset -> mode -> columns
MODE_FEATURES = FEATURE_SETS[1]
MODE_SOURCES = {"seeds": SRC["knn"] | SRC["cent"], "prompt": SRC["title"] | SRC["text"], "both": 15}
DEFAULTS = {"alpha": 0.3, "gamma": 0.5, "knn_k": 200, "title_k": 200, "clap_k": 100, "m": 20, "p": 1.0}


@dataclass
class Train:
    """Catalog-derived training signal: X (playlists x tracks), X.T, row lengths, column counts."""
    X: sp.csr_matrix
    XT: sp.csr_matrix
    idx: TitleIndex
    lens: np.ndarray = field(init=False)
    occ: np.ndarray = field(init=False)
    _pow: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.lens = np.maximum(self.X.getnnz(axis=1), 1).astype("float32")
        self.occ = np.asarray(self.X.sum(axis=0), dtype="float32").ravel()

    def denom(self, alpha: float) -> np.ndarray:
        if alpha not in self._pow:
            self._pow[alpha] = np.maximum(self.occ, 1) ** alpha
        return self._pow[alpha]

    def own(self, drop) -> np.ndarray:
        """Track columns of row `drop` (empty when None)."""
        if drop is None:
            return np.zeros(0, dtype=np.int64)
        return self.X.indices[self.X.indptr[drop]:self.X.indptr[drop + 1]].astype(np.int64)

    def occ_loo(self, rows, drop=None) -> np.ndarray:
        """Column counts at `rows` with row `drop` removed."""
        out = self.occ[rows].copy()
        if drop is not None:
            out -= np.isin(rows, self.own(drop))
        return out


_CACHE: dict = {}


def train_data(store) -> Train:
    """Train for this store (shares title.py's cached TitleIndex, so X is loaded once)."""
    hit = _CACHE.get("tr")
    if hit is None or hit[0] is not store:
        idx = _index(store)
        _CACHE["tr"] = hit = (store, Train(idx.tm.X, idx.tm.item_users(), idx))
    return hit[1]


def knn_scores(tr: Train, seeds, alpha=0.0, gamma=0.0, drop=None) -> np.ndarray | None:
    """cooc.cooc_scores with row `drop` removed: dense scores (seeds zeroed), or None when cold."""
    s = np.unique(np.asarray(list(seeds), dtype=np.int64))
    if len(s) == 0:
        return None
    u = np.asarray(tr.XT[s].sum(axis=0), dtype="float32").ravel()
    if drop is not None:
        u[drop] = 0
    if not u.any():
        return None
    if gamma:
        u = u / tr.lens ** gamma
    raw = (sp.csr_matrix(u) @ tr.X).toarray().ravel()
    sc = raw / tr.denom(alpha) if alpha else raw
    if alpha and drop is not None:
        own = tr.own(drop)
        sc[own] = raw[own] / np.maximum(tr.occ[own] - 1, 1) ** alpha
    sc[s] = 0
    return sc if sc.any() else None


def title_weights(idx: TitleIndex, title: str, m=20, p=1.0, drop=None):
    """(1 x n_playlists weights, exact flag, size): same-title playlists, else sim^p over the top-m
    TF-IDF neighbour titles; row `drop` always gets weight 0. None when nothing matches."""
    norm = normalize(title)
    t = idx.tid.get(norm)
    members = idx.playlists(t) if t is not None else np.zeros(0, dtype=np.int64)
    if drop is not None:
        members = members[members != drop]
    n_pl = len(idx.tm.titles)
    if len(members):
        W = sp.csr_matrix((np.ones(len(members), "float32"), (np.zeros(len(members), int), members)),
                          shape=(1, n_pl))
        return W, 1.0, len(members)
    # The own title then holds one neighbour slot with sim 1; take one more so m others remain.
    W = idx.neighbours([norm], m + (t is not None), p).tolil()
    if drop is not None:
        W[0, drop] = 0
    W = W.tocsr()
    W.eliminate_zeros()
    return (W, 0.0, W.nnz) if W.nnz else None


def _positions(rows: np.ndarray, top) -> np.ndarray:
    """Rank (0-based) of each row in `top`, NaN when absent."""
    out = np.full(len(rows), np.nan, dtype="float32")
    if top is not None and len(top):
        where = {int(r): i for i, r in enumerate(top)}
        for j, r in enumerate(rows):
            out[j] = where.get(int(r), np.nan)
    return out


def example_features(tr: Train, store, seeds, title, n_seeds, cent, text, cent_rows, text_rows,
                     cfg=None, drop=None):
    """Union candidates of all available sources -> (rows, F [len(FEATURES)], src bitmask).

    seeds: catalog rows; title/cent/text may be None; cent_rows/text_rows: CLAP top lists (seeds
    excluded). Candidates sharing a seed recording key are removed (the scorer drops them)."""
    c = {**DEFAULTS, **(cfg or {})}
    seeds = np.asarray(sorted(set(int(s) for s in seeds)), dtype=np.int64)
    knn = knn_scores(tr, seeds, c["alpha"], c["gamma"], drop) if len(seeds) else None
    knn_top = _top(knn, c["knn_k"]) if knn is not None else None
    tw = title_weights(tr.idx, title, c["m"], c["p"], drop) if title is not None else None
    ts = (tw[0] @ tr.X).toarray().ravel() if tw is not None else None
    title_top = _top(ts, c["title_k"]) if ts is not None else None
    lists = {"knn": knn_top, "title": title_top,
             "cent": None if cent_rows is None else np.asarray(cent_rows)[:c["clap_k"]],
             "text": None if text_rows is None else np.asarray(text_rows)[:c["clap_k"]]}
    parts = [np.asarray(v, dtype=np.int64) for v in lists.values() if v is not None]
    rows = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    rows = rows[rows >= 0]
    seed_keys = {store.keys[s] for s in seeds}
    if seed_keys:
        rows = rows[np.fromiter((store.keys[r] not in seed_keys for r in rows), bool, len(rows))]
    src = np.zeros(len(rows), dtype=np.uint8)
    for name, top in lists.items():
        if top is not None:
            src |= np.isin(rows, top).astype(np.uint8) * SRC[name]
    F = np.full((len(rows), len(FEATURES)), np.nan, dtype="float32")
    col = {f: i for i, f in enumerate(FEATURES)}
    if knn is not None:
        F[:, col["knn"]] = knn[rows]
        F[:, col["knn_rank"]] = _positions(rows, knn_top)
        F[:, col["knn_rel"]] = knn[rows] / knn.max()
    if ts is not None:
        F[:, col["title"]] = ts[rows]
        F[:, col["title_rank"]] = _positions(rows, title_top)
        F[:, col["title_frac"]] = ts[rows] / tw[0].sum()
        F[:, col["title_exact"]] = tw[1]
        F[:, col["title_n"]] = np.log1p(tw[2])
    vecs = store.vectors[rows]
    if cent is not None:
        F[:, col["cent_sim"]] = vecs @ cent
        F[:, col["cent_rank"]] = _positions(rows, lists["cent"])
    if text is not None:
        F[:, col["text_sim"]] = vecs @ text
        F[:, col["text_rank"]] = _positions(rows, lists["text"])
    F[:, col["log_occ"]] = np.log1p(tr.occ_loo(rows, drop))
    F[:, col["n_seeds"]] = n_seeds
    if len(seeds):
        arts = [store.artists[s] for s in seeds]
        count = {a: arts.count(a) for a in set(arts) if a}
        F[:, col["artist_seeds"]] = [count.get(store.artists[r], 0) for r in rows]
        F[:, col["artist_frac"]] = F[:, col["artist_seeds"]] / len(seeds)
    return rows, F, src


def add_relative(F: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Fill the per-example relative columns in place; `starts` are the first rows of each example's
    (mode-filtered) candidate block, so relative features see exactly the candidates the model ranks."""
    if len(F) == 0:
        return F
    col = {f: i for i, f in enumerate(FEATURES)}
    sizes = np.diff(np.r_[starts, len(F)])
    gid = np.repeat(np.arange(len(starts)), sizes)
    for src_f, dst in (("cent_sim", "cent_rel"), ("text_sim", "text_rel")):
        x = F[:, col[src_f]]
        mx = np.fmax.reduceat(x, starts)          # NaN only when the whole block is NaN
        F[:, col[dst]] = x - mx[gid]
    t = F[:, col["title"]]
    F[:, col["title_rel"]] = t / np.maximum(np.fmax.reduceat(t, starts), 1e-9)[gid]
    order = np.lexsort((F[:, col["log_occ"]], gid))   # stable: ties keep candidate order
    pos = np.empty(len(F), dtype=np.float64)
    pos[order] = np.arange(len(F)) - np.repeat(starts, sizes)
    F[:, col["occ_pct"]] = (pos + 0.5) / sizes[gid]
    return F


def mode_view(rows, F, src, mode, names=None):
    """Candidates and feature columns (`names`, default MODE_FEATURES[mode]) a `mode` model sees;
    relative features are computed over the mode's candidates only."""
    keep = (src & MODE_SOURCES[mode]) > 0
    cols = [FEATURES.index(f) for f in (names or MODE_FEATURES[mode])]
    G = add_relative(F[keep].copy(), np.zeros(1 if keep.any() else 0, dtype=np.int64))
    return rows[keep], G[:, cols], keep
