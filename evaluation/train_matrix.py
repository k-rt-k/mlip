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


def load_train_matrix(store_ids: list[str], *, data=None, archive=None, splits_dir=None) -> TrainMatrix:
    """Cached matrix (cache/train-matrix-<ids hash>.npz) or build it.

    Stamped like `train_occurrences`: sha256 of exclude_pids.json, archive.zip and the id list.
    """
    root = data_path() if data is None else data
    archive = root / "mpd" / "archive.zip" if archive is None else archive
    splits_dir = root / "splits" / "v1" if splits_dir is None else splits_dir
    load_exclude_pids(splits_dir)   # verifies exclude_pids.json against SPLITS.json
    ids_hash = hashlib.sha256("\n".join(store_ids).encode()).hexdigest()
    stamp = {"exclude_pids_sha256": file_hash(splits_dir / "exclude_pids.json"),
             "archive_sha256": file_hash(archive), "ids_sha256": ids_hash}
    path = root / "cache" / f"train-matrix-{ids_hash[:16]}.npz"
    stamp_path = path.with_suffix(".json")
    if path.exists() and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp:
        return _load(path)
    m = build_train_matrix(store_ids, data=root, archive=archive, splits_dir=splits_dir)
    _save(path, m, stamp)
    return m
