"""Full-catalog store (vectors, recording keys, popularity, artists) shared by all methods."""
import json
import sqlite3
from dataclasses import dataclass

import numpy as np

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
from evaluation.mpd_playlists import occurrences
from evaluation.recordings import recording_key
from retrieval import RetrievalIndex
from retrieval.catalog import normalized_vectors

FULL_TOTAL = 1_025_994


@dataclass
class CatalogStore:
    ids: list[str]
    vectors: np.ndarray        # float32 N x D, L2-normalised
    keys: list[str]            # recording key per row
    occurrences: np.ndarray    # int64 per row (0 if unknown)
    artists: list[str]
    row_of: dict[str, int]

    def subset(self, rows: list[int]) -> "CatalogStore":
        ids = [self.ids[r] for r in rows]
        return CatalogStore(ids, self.vectors[rows], [self.keys[r] for r in rows],
                            self.occurrences[rows], [self.artists[r] for r in rows],
                            {i: n for n, i in enumerate(ids)})


def _full_vectors(root, index_dir, expect_total):
    """Reconstruct all vectors once; cache as .npy keyed by index.faiss hash."""
    npy = root / "cache" / "catalog-full.npy"
    stamp = npy.with_name(npy.name + ".sha256")
    digest = file_hash(index_dir / "index.faiss")
    ids = json.loads((index_dir / "catalog.json").read_text())
    assert len(ids) == expect_total, f"catalog has {len(ids)} rows, expected {expect_total}"
    if npy.exists() and stamp.exists() and stamp.read_text() == digest:
        return ids, np.load(npy)
    index = RetrievalIndex.load(index_dir)
    assert index.index.ntotal == expect_total and list(index.ids) == ids
    vectors = index.index.reconstruct_n(0, index.index.ntotal).astype("float32")
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, vectors)
    stamp.write_text(digest)
    return ids, vectors


def _lookup_meta(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {i: (isrc, artist) for i, isrc, artist in
                con.execute("SELECT id, isrc, artist FROM tracks")}
    finally:
        con.close()


def _full(root, expect_total):
    ids, vectors = _full_vectors(root, root / "serving" / "index", expect_total)
    meta = _lookup_meta(root / "serving" / "evaluation-app-lookup.sqlite")
    occ = occurrences(root / "mpd" / "catalog.sqlite")
    keys = [recording_key({"isrc": meta[i][0]}, "mpd:" + i) for i in ids]
    return CatalogStore(ids, vectors, keys, np.array([occ.get(i, 0) for i in ids], dtype=np.int64),
                        [meta[i][1] or "" for i in ids], {i: n for n, i in enumerate(ids)})


def _pool(root):
    ids, vecs = [], []
    for name in ("clap.npz", "seed-youtube-clap.npz"):
        path = root / "ytm-eval" / name
        if path.exists():
            with np.load(path, allow_pickle=False) as d:
                ids += [f"yt:{i}" for i in d["ids"]]
                vecs.append(np.asarray(d["vectors"], dtype=np.float32))
    vectors = normalized_vectors(np.concatenate(vecs)).astype("float32")
    n = len(ids)
    return CatalogStore(ids, vectors, list(ids), np.zeros(n, dtype=np.int64), [""] * n,
                        {i: r for r, i in enumerate(ids)})


def load_direct_seed_vectors(data=None) -> dict[str, np.ndarray]:
    """video_id -> normalised CLAP vector for YTM seeds (clap.npz first, then seed-youtube-clap.npz)."""
    root = data_path() if data is None else data
    out = {}
    for name in ("clap.npz", "seed-youtube-clap.npz"):
        path = root / "ytm-eval" / name
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as d:
            vecs = normalized_vectors(np.asarray(d["vectors"], dtype=np.float32))
            for i, v in zip(d["ids"], vecs, strict=True):
                out.setdefault(str(i), v)
    return out


def load_catalog(kind="full", *, data=None, expect_total=FULL_TOTAL) -> CatalogStore:
    """kind: "full" (1.03M MPD), "sub" (mpd-sub.json subset, full order) or "pool" (YTM clips)."""
    root = data_path() if data is None else data
    if kind == "pool":
        return _pool(root)
    store = _full(root, expect_total)
    if kind == "full":
        return store
    if kind != "sub":
        raise ValueError(f"unknown catalog kind: {kind}")
    keep = set(json.loads((root / "splits" / "v1" / "mpd-sub.json").read_text()))
    return store.subset([r for r, i in enumerate(store.ids) if i in keep])
