"""Full-catalog store (vectors, recording keys, popularity, artists) shared by all methods.

Popularity (`occurrences`) is counted over TRAINING playlists only (mpd-dev/mpd-test excluded), so
neither methods nor guardrails ever see counts that include held-out playlists.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass

import numpy as np

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
from evaluation.mpd_playlists import count_occurrences, iter_train_playlists, load_exclude_pids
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
    _atomic_save(npy, vectors)   # parallel workers on a cold cache never read a partial file
    _atomic_write_text(stamp, digest)
    return ids, vectors


def _atomic_save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        np.save(f, arr)
    os.chmod(tmp, 0o644)   # mkstemp creates 0600
    os.replace(tmp, path)


def _atomic_write_text(path, text: str):
    """tmp + rename for small stamp files (a torn JSON read would crash a reader)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def train_occurrences(ids: list[str], *, data=None, archive=None, splits_dir=None) -> np.ndarray:
    """int64 training-playlist occurrence counts aligned to `ids` (one archive pass on a cache miss).

    Cache: cache/occurrences-train.npy, stamped (occurrences-train.json) with the sha256 of
    exclude_pids.json, of archive.zip (full hash, ~3 s for 5.6 GB) and of the id list; any change rebuilds.
    """
    root = data_path() if data is None else data
    archive = root / "mpd" / "archive.zip" if archive is None else archive
    splits_dir = root / "splits" / "v1" if splits_dir is None else splits_dir
    load_exclude_pids(splits_dir)   # verifies exclude_pids.json against SPLITS.json
    stamp = {"exclude_pids_sha256": file_hash(splits_dir / "exclude_pids.json"),
             "archive_sha256": file_hash(archive),
             "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    npy, stamp_path = root / "cache" / "occurrences-train.npy", root / "cache" / "occurrences-train.json"
    if npy.exists() and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp:
        return np.load(npy)
    counts = count_occurrences(iter_train_playlists(archive, splits_dir=splits_dir), ids)
    _atomic_save(npy, counts)
    _atomic_write_text(stamp_path, json.dumps(stamp, indent=1, sort_keys=True))
    return counts


def load_occurrences_cache(ids: list[str], *, data=None) -> np.ndarray:
    """Cached occurrence counts (cache/occurrences-train.npy) with no archive or splits access.

    Verifies only the stamp's ids_sha256 against `ids`; for serving."""
    root = data_path() if data is None else data
    stamp = json.loads((root / "cache" / "occurrences-train.json").read_text())
    if stamp.get("ids_sha256") != hashlib.sha256("\n".join(ids).encode()).hexdigest():
        raise ValueError("occurrences-train.json ids_sha256 does not match the catalog ids")
    return np.load(root / "cache" / "occurrences-train.npy")


def catalog_file(kind: str, data=None):
    """File whose hash identifies a catalog: mpd-sub.json for "sub", serving/index/catalog.json for "full"."""
    root = data_path() if data is None else data
    files = {"full": root / "serving" / "index" / "catalog.json", "sub": root / "splits" / "v1" / "mpd-sub.json"}
    if kind not in files:
        raise ValueError(f"no catalog hash for kind {kind!r}")
    return files[kind]


POOL_FILES = ("clap.npz", "seed-youtube-clap.npz")
POST2017 = "+post2017"   # suffix: append post-2017 non-answer songs (post2017/clap.npz) to "full" or "full+pool"
# Catalog extensions appended by kind suffix: suffix -> (npz under the data root, row-id prefix). Rows are keyed by ISRC
# and added only when their key is new; occurrences 0. "+p17test" = the Q7 post-2017 test-set songs
# (experiments/temporal/p17test_data.py), appended after "+post2017".
EXTENSIONS = {POST2017: (("post2017", "clap.npz"), "p17"), "+p17test": (("post2017", "testset", "clap.npz"), "p17t")}


def post2017_file(root):
    """LAION-DISCO songs released 2018+ (spotify/scripts/post2017_collect.py): ids, vectors, isrc, artist."""
    return extension_file(root, POST2017)


def extension_file(root, suffix):
    return root.joinpath(*EXTENSIONS[suffix][0])


def _extension_suffix(kind: str) -> str | None:
    return next((s for s in EXTENSIONS if kind.endswith(s)), None)


def catalog_hash(kind: str, data=None, **key_inputs) -> str | None:
    """sha256 of the identifying file; "full+pool": sha256 over the hashes of catalog.json, the pool npz
    files and every file deciding the pool keys (deezer_map, lookup db, YTM dataset, references).
    None when a needed file is missing (no pool npz at all counts as missing)."""
    root = data_path() if data is None else data
    suffix = _extension_suffix(kind)
    if suffix:
        base, extra = catalog_hash(kind[:-len(suffix)], root, **key_inputs), extension_file(root, suffix)
        if base is None or not extra.exists():
            return None
        return hashlib.sha256(f"{base}\n{file_hash(extra)}".encode()).hexdigest()
    if kind == "full+pool":
        from evaluation.pool_keys import key_input_files
        pool = [root / "ytm-eval" / n for n in POOL_FILES if (root / "ytm-eval" / n).exists()]
        parts = [catalog_file("full", root)] + pool + key_input_files(root, **key_inputs)
        if not pool or not all(p.exists() for p in parts):
            return None
        return hashlib.sha256("\n".join(file_hash(p) for p in parts).encode()).hexdigest()
    path = catalog_file(kind, root)
    return file_hash(path) if path.exists() else None


def _lookup_meta(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {i: (isrc, artist) for i, isrc, artist in
                con.execute("SELECT id, isrc, artist FROM tracks")}
    finally:
        con.close()


def store_from_parts(ids, vectors, lookup_path, occurrences) -> CatalogStore:
    """Full-catalog store from given ids, vectors, occurrences and the lookup sqlite (keys, artists)."""
    meta = _lookup_meta(lookup_path)
    keys = [recording_key({"isrc": meta[i][0]}, "mpd:" + i) for i in ids]
    return CatalogStore(ids, vectors, keys, occurrences,
                        [meta[i][1] or "" for i in ids], {i: n for n, i in enumerate(ids)})


def _full(root, expect_total):
    ids, vectors = _full_vectors(root, root / "serving" / "index", expect_total)
    occ = train_occurrences(ids, data=root)
    return store_from_parts(ids, vectors, root / "serving" / "evaluation-app-lookup.sqlite", occ)


def _pool(root):
    ids, vecs = [], []
    for name in POOL_FILES:
        path = root / "ytm-eval" / name
        if path.exists():
            with np.load(path, allow_pickle=False) as d:
                ids += [f"yt:{i}" for i in d["ids"]]
                vecs.append(np.asarray(d["vectors"], dtype=np.float32))
    vectors = normalized_vectors(np.concatenate(vecs)).astype("float32")
    n = len(ids)
    return CatalogStore(ids, vectors, list(ids), np.zeros(n, dtype=np.int64), [""] * n,
                        {i: r for r, i in enumerate(ids)})


def _post2017(root, suffix=POST2017):
    """(store of an extension's rows with ids "<prefix>:<id>" (post-2017: "p17:<id>"), their ISRC recording keys)."""
    with np.load(extension_file(root, suffix), allow_pickle=False) as d:
        ids = [f"{EXTENSIONS[suffix][1]}:{i}" for i in d["ids"]]
        vectors = normalized_vectors(np.asarray(d["vectors"], dtype=np.float32)).astype("float32")
        keys = [recording_key({"isrc": str(i)}, f) for i, f in zip(d["isrc"], ids)]
        artists = [str(a) for a in d["artist"]]
    n = len(ids)
    return CatalogStore(ids, vectors, list(ids), np.zeros(n, dtype=np.int64), artists,
                        {i: r for r, i in enumerate(ids)}), keys


def _append(store, pool, keys):
    """`store` followed by `pool` rows (first per key) whose recording key (`keys`, per pool row)
    is absent from `store`. Peak memory ~2x the full matrix (concatenate copies it)."""
    seen = set(store.keys)
    add = []
    for r, k in enumerate(keys):
        if k not in seen:
            seen.add(k)
            add.append(r)
    pool = pool.subset(add)
    pool.keys = [keys[r] for r in add]
    ids = store.ids + pool.ids
    return CatalogStore(ids, np.concatenate([store.vectors, pool.vectors]), store.keys + pool.keys,
                        np.concatenate([store.occurrences, pool.occurrences]), store.artists + pool.artists,
                        {i: n for n, i in enumerate(ids)})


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


def load_catalog(kind="full", *, data=None, expect_total=FULL_TOTAL, **key_inputs) -> CatalogStore:
    """kind: "full" (1.03M MPD), "sub" (mpd-sub.json subset, full order), "pool" (YTM clips),
    "full+pool" (full, then pool rows keyed by `pool_keys.video_keys` (the ytm_test keyer) whose key is not
    in full; added rows have occurrences 0), or either of those + "+post2017" (then post-2017 rows whose
    ISRC key is new; occurrences 0), then optionally "+p17test" (Q7 test-set songs, same rule). `key_inputs` (dataset, references, deezer_map, lookup) override
    the default key files. Keying reads YTM track metadata, incl. held-out songs."""
    root = data_path() if data is None else data
    suffix = _extension_suffix(kind)
    if suffix:
        store = load_catalog(kind[:-len(suffix)], data=root, expect_total=expect_total, **key_inputs)
        extra, keys = _post2017(root, suffix)
        return _append(store, extra, keys)
    if kind == "pool":
        return _pool(root)
    store = _full(root, expect_total)
    if kind == "full":
        return store
    if kind == "full+pool":
        from evaluation.pool_keys import video_keys   # lazy: ytm_test imports this module
        pool = _pool(root)
        keys = video_keys([i[3:] for i in pool.ids], store, root, **key_inputs)
        return _append(store, pool, [keys[i[3:]] for i in pool.ids])
    if kind != "sub":
        raise ValueError(f"unknown catalog kind: {kind}")
    keep = set(json.loads((root / "splits" / "v1" / "mpd-sub.json").read_text()))
    return store.subset([r for r, i in enumerate(store.ids) if i in keep])
