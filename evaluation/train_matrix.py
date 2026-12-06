"""Shared binary playlist x track training matrix (training playlists only; dev/test excluded).

Built from `iter_train_playlists` in one archive pass and cached like `train_occurrences`.
"""
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
from evaluation.mpd_playlists import iter_train_playlists, load_exclude_pids

APPENDED_ROW_PREFIXES = ("yt:", "p17:", "p17t:")   # ids of rows catalog_store appends after the MPD rows


STAMP_KEYS = ("archive_sha256", "exclude_pids_sha256", "ids_sha256")
_PRELOADED: dict[str, tuple["TrainMatrix", dict]] = {}   # ids sha -> (matrix, stamp), set by preload_train_cache


@dataclass
class TrainMatrix:
    X: sp.csr_matrix          # float32 n_playlists x n_tracks, binary
    titles: list[str]         # raw playlist names, row-aligned
    pids: np.ndarray          # int64
    modified_at: np.ndarray   # int64
    _item_users: sp.csr_matrix | None = field(default=None, repr=False, compare=False)

    def item_users(self) -> sp.csr_matrix:
        """X.T as CSR (tracks x playlists), built once."""
        if self._item_users is None:
            self._item_users = self.X.T.tocsr()
        return self._item_users

    def columns(self, rows: list[int]) -> "TrainMatrix":
        """Column-sliced copy (e.g. the sub catalog from full: pass its row indices in full order)."""
        return TrainMatrix(self.X[:, rows].tocsr(), self.titles, self.pids, self.modified_at)


def build_train_matrix(store_ids: list[str], *, data=None, archive=None, splits_dir=None) -> TrainMatrix:
    """One streaming pass; tracks outside `store_ids` are dropped, duplicates collapsed."""
    root = data_path() if data is None else data
    archive = root / "mpd" / "archive.zip" if archive is None else archive
    splits_dir = root / "splits" / "v1" if splits_dir is None else splits_dir
    col = {i: n for n, i in enumerate(store_ids)}
    chunks, lens, titles, pids, mods = [], [], [], [], []
    buf: list[np.ndarray] = []
    for p in iter_train_playlists(archive, splits_dir=splits_dir):
        cols = np.unique(np.fromiter((col[t] for t in p.track_ids if t in col), dtype=np.int32))
        buf.append(cols)
        lens.append(len(cols)); titles.append(p.name); pids.append(p.pid); mods.append(p.modified_at)
        if len(buf) >= 10_000:   # bound the number of small arrays held
            chunks.append(np.concatenate(buf)); buf = []
    if buf:
        chunks.append(np.concatenate(buf))
    indices = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int32)
    indptr = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    X = sp.csr_matrix((np.ones(len(indices), dtype=np.float32), indices, indptr),
                      shape=(len(lens), len(store_ids)))
    return TrainMatrix(X, titles, np.array(pids, dtype=np.int64), np.array(mods, dtype=np.int64))


def _save(path: Path, m: TrainMatrix, stamp: dict):
    enc = [t.encode() for t in m.titles]
    blob = np.frombuffer(b"".join(enc), dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum([len(e) for e in enc], dtype=np.int64)])
    _atomic_save_npz(path, dict(indptr=m.X.indptr, indices=m.X.indices, shape=np.array(m.X.shape),
                                pids=m.pids, modified_at=m.modified_at, titles_blob=blob,
                                title_offsets=offsets))
    from evaluation.catalog_store import _atomic_write_text   # lazy: catalog_store is heavier
    _atomic_write_text(path.with_suffix(".json"), json.dumps(stamp, indent=1, sort_keys=True))


def _atomic_save_npz(path: Path, arrays: dict):
    """tmp + rename (mode 0644, as catalog_store._atomic_save) for an npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        np.savez(f, **arrays)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _load(path: Path) -> TrainMatrix:
    with np.load(path, allow_pickle=False) as d:
        shape = tuple(int(s) for s in d["shape"])
        X = sp.csr_matrix((np.ones(len(d["indices"]), dtype=np.float32), d["indices"], d["indptr"]), shape=shape)
        blob, off = d["titles_blob"].tobytes(), d["title_offsets"]
        titles = [blob[off[i]:off[i + 1]].decode() for i in range(len(off) - 1)]
        return TrainMatrix(X, titles, d["pids"], d["modified_at"])


def _ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def preload_train_cache(store_ids: list[str], *, data=None) -> TrainMatrix:
    """Load the cached matrix and register it, without archive.zip, splits/ or exclude_pids.json.

    Only the stamp's ids_sha256 is verified (the cache was built from the audited archive); for serving.
    """
    root = data_path() if data is None else data
    ids_hash = _ids_sha(store_ids)
    path = root / "cache" / f"train-matrix-{ids_hash[:16]}.npz"
    stamp = json.loads(path.with_suffix(".json").read_text())
    if stamp.get("ids_sha256") != ids_hash:
        raise ValueError(f"{path}: stamp ids_sha256 does not match the catalog ids")
    m = _load(path)
    _PRELOADED[ids_hash] = (m, stamp)
    return m


def clear_preloaded() -> None:
    """Empty the preload registry (tests)."""
    _PRELOADED.clear()


def cache_stamp(ids) -> dict:
    """The train-matrix cache stamp (exclude-list, archive and id-list sha256s) for this id list."""
    ids_hash = _ids_sha(ids)
    if ids_hash in _PRELOADED:
        return _PRELOADED[ids_hash][1]
    return json.loads(data_path("cache", f"train-matrix-{ids_hash[:16]}.json").read_text())


def train_stamp(store) -> dict:
    """Stamp a checkpoint records: the store's cache stamp plus its id count (`n_ids`)."""
    return {**cache_stamp(store.ids), "n_ids": len(store.ids)}


def check_train_stamp(ck: dict, store, path: str) -> None:
    """Refuse unless store.ids STARTS WITH the checkpoint's id list (full+pool appends pool rows to full)
    and the current cache stamp of that prefix matches (same exclude list and archive)."""
    n = ck.get("n_ids")
    if n is None:   # legacy checkpoints (no n_ids): the prefix before any appended row (pool `yt:`, extension `p17*:`)
        n = next((r for r, i in enumerate(store.ids) if i.startswith(APPENDED_ROW_PREFIXES)), len(store.ids))
    ids = list(store.ids[:n])
    try:
        cur = cache_stamp(ids) if len(ids) == n and _ids_sha(ids) == ck["ids_sha256"] else None
    except FileNotFoundError:
        cur = None
    if cur is None or any(cur.get(k) != ck.get(k) for k in STAMP_KEYS):
        raise RuntimeError(f"{path}: train-matrix stamp differs from the current cache "
                           "(or the catalog ids do not start with the checkpoint's)")


def load_train_matrix(store_ids: list[str], *, data=None, archive=None, splits_dir=None) -> TrainMatrix:
    """Cached matrix (cache/train-matrix-<ids hash>.npz) or build it.

    Stamped like `train_occurrences`: sha256 of exclude_pids.json, archive.zip and the id list.
    Returns the object registered by `preload_train_cache` when the ids are registered.
    """
    if _ids_sha(store_ids) in _PRELOADED:
        return _PRELOADED[_ids_sha(store_ids)][0]
    root = data_path() if data is None else data
    archive = root / "mpd" / "archive.zip" if archive is None else archive
    splits_dir = root / "splits" / "v1" if splits_dir is None else splits_dir
    load_exclude_pids(splits_dir)   # verifies exclude_pids.json against SPLITS.json
    ids_hash = _ids_sha(store_ids)
    stamp = {"exclude_pids_sha256": file_hash(splits_dir / "exclude_pids.json"),
             "archive_sha256": file_hash(archive), "ids_sha256": ids_hash}
    path = root / "cache" / f"train-matrix-{ids_hash[:16]}.npz"
    stamp_path = path.with_suffix(".json")
    if path.exists() and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp:
        return _load(path)
    m = build_train_matrix(store_ids, data=root, archive=archive, splits_dir=splits_dir)
    _save(path, m, stamp)
    return m
