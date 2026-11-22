"""Catalog store tests on a tiny fake index (never the real 1M-track one)."""
import json
import sqlite3
import zipfile

import numpy as np
import pytest

from autoresearch.provenance import file_hash
from evaluation.catalog_store import CatalogStore, catalog_hash, load_catalog, train_occurrences
from evaluation_app.retrieval_service import build_lookup
from retrieval import EmbeddingCatalog, IndexConfig, RetrievalIndex

ROWS = [("a1", "Alpha", "Ann", 100, "USAAA0000001"), ("b2", "Beta", "Bob", 200, None),
        ("c3", "Gamma", "Cy", 300, "us-aaa-0000003"), ("d4", "Delta", "Di", 150, "")]
OCC = {"a1": 7, "c3": 2}   # train-only counts; pid 9 (held out) adds b2 x5 and a1 x3, never counted


def _write_mpd(root, exclude=(9,)):
    pls = [{"pid": 1, "name": "x", "modified_at": 0,
            "tracks": [{"track_uri": f"spotify:track:{t}"} for t in ["a1"] * 4 + ["c3"]]},
           {"pid": 2, "name": "y", "modified_at": 0,
            "tracks": [{"track_uri": f"spotify:track:{t}"} for t in ["a1"] * 3 + ["c3", "zz"]]},
           {"pid": 9, "name": "held", "modified_at": 0,
            "tracks": [{"track_uri": f"spotify:track:{t}"} for t in ["b2"] * 5 + ["a1"] * 3]}]
    (root / "mpd").mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "mpd" / "archive.zip", "w") as z:
        z.writestr("data/mpd.slice.0-999.json", json.dumps({"playlists": pls}))
    sp = root / "splits" / "v1"
    sp.mkdir(parents=True, exist_ok=True)
    (sp / "exclude_pids.json").write_text(json.dumps(list(exclude)))
    (sp / "SPLITS.json").write_text(json.dumps({"files": {"exclude_pids.json": file_hash(sp / "exclude_pids.json")}}))


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(4, 12)).astype("float32")
    index = RetrievalIndex.build(EmbeddingCatalog([r[0] for r in ROWS], v), IndexConfig("exact"))
    index.save(tmp_path / "serving" / "index")
    src = tmp_path / "src.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE tracks (id TEXT, title TEXT, artist TEXT, duration INTEGER, isrc TEXT)")
    con.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)", ROWS)
    con.commit(); con.close()
    build_lookup(src, tmp_path / "serving" / "evaluation-app-lookup.sqlite")
    (tmp_path / "mpd").mkdir()
    con = sqlite3.connect(tmp_path / "mpd" / "catalog.sqlite")   # dev/test-inclusive counts: never used
    con.execute("CREATE TABLE tracks (id TEXT, occurrences INTEGER)")
    con.executemany("INSERT INTO tracks VALUES (?,?)", [("a1", 999), ("b2", 999)])
    con.commit(); con.close()
    _write_mpd(tmp_path)
    return tmp_path


def test_full_catalog_fields(data):
    s = load_catalog("full", data=data, expect_total=4)
    assert isinstance(s, CatalogStore)
    assert s.ids == ["a1", "b2", "c3", "d4"]
    assert s.vectors.dtype == np.float32 and s.vectors.shape == (4, 12)
    np.testing.assert_allclose(np.linalg.norm(s.vectors, axis=1), 1, atol=1e-5)
    assert s.keys == ["isrc:USAAA0000001", "mpd:b2", "isrc:USAAA0000003", "mpd:d4"]
    assert s.occurrences.dtype == np.int64 and s.occurrences.tolist() == [7, 0, 2, 0]
    assert s.artists == ["Ann", "Bob", "Cy", "Di"]
    assert s.row_of == {"a1": 0, "b2": 1, "c3": 2, "d4": 3}


def test_total_assertion(data):
    with pytest.raises(AssertionError):
        load_catalog("full", data=data)  # default expects the real 1,025,994 rows


def test_cache_written_reused_and_invalidated(data):
    a = load_catalog("full", data=data, expect_total=4)
    npy = data / "cache" / "catalog-full.npy"
    assert npy.exists()
    b = load_catalog("full", data=data, expect_total=4)  # cache hit
    np.testing.assert_array_equal(a.vectors, b.vectors)
    np.save(npy, np.zeros((4, 12), "float32"))  # poison cache, then change index hash
    (data / "cache" / "catalog-full.npy.sha256").write_text("stale")
    c = load_catalog("full", data=data, expect_total=4)
    np.testing.assert_array_equal(a.vectors, c.vectors)


def test_sub_preserves_full_order(data):
    (data / "splits" / "v1" / "mpd-sub.json").write_text(json.dumps(["c3", "a1"]))
    s = load_catalog("sub", data=data, expect_total=4)
    assert s.ids == ["a1", "c3"] and s.row_of == {"a1": 0, "c3": 1}
    assert s.keys == ["isrc:USAAA0000001", "isrc:USAAA0000003"]
    assert s.vectors.shape == (2, 12) and s.occurrences.tolist() == [7, 2]


def test_pool_uses_yt_keys(data):
    d = data / "ytm-eval"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["v1", "v2"], vectors=np.eye(2, 12, dtype="float32") * 3)
    np.savez(d / "seed-youtube-clap.npz", ids=["v3"], vectors=np.ones((1, 12), "float32"))
    s = load_catalog("pool", data=data)
    assert s.ids == s.keys == ["yt:v1", "yt:v2", "yt:v3"]
    np.testing.assert_allclose(np.linalg.norm(s.vectors, axis=1), 1, atol=1e-5)
    assert s.occurrences.tolist() == [0, 0, 0]


def test_direct_seed_vectors_merge_order_and_normalise(tmp_path):
    from evaluation.catalog_store import load_direct_seed_vectors
    d = tmp_path / "ytm-eval"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["v1"], vectors=np.array([[3.0, 4.0]], "float32"))
    np.savez(d / "seed-youtube-clap.npz", ids=["v1", "v2"], vectors=np.array([[1.0, 0], [0, 2.0]], "float32"))
    out = load_direct_seed_vectors(tmp_path)
    np.testing.assert_allclose(out["v1"], [0.6, 0.8], atol=1e-6)   # clap.npz wins
    np.testing.assert_allclose(out["v2"], [0, 1.0], atol=1e-6)


def test_train_occurrences_cache_built_stamped_and_invalidated(data):
    ids = ["a1", "b2", "c3", "d4"]
    assert train_occurrences(ids, data=data).tolist() == [7, 0, 2, 0]
    npy = data / "cache" / "occurrences-train.npy"
    stamp = json.loads((data / "cache" / "occurrences-train.json").read_text())
    assert npy.stat().st_mode & 0o777 == 0o644
    assert npy.exists() and set(stamp) == {"exclude_pids_sha256", "archive_sha256", "ids_sha256"}
    np.save(npy, np.full(4, 42, "int64"))                    # cache hit returns the cached array
    assert train_occurrences(ids, data=data).tolist() == [42] * 4
    _write_mpd(data, exclude=(9, 2))                          # new exclude list => stale stamp => rebuild
    assert train_occurrences(ids, data=data).tolist() == [4, 0, 1, 0]
    assert train_occurrences(["c3", "a1"], data=data).tolist() == [1, 4]   # ids change => rebuild


def test_train_occurrences_refuse_unverified_exclude(data):
    (data / "splits" / "v1" / "exclude_pids.json").write_text("[]")
    with pytest.raises(ValueError):
        train_occurrences(["a1"], data=data)


def _write_pool(data):
    d = data / "ytm-eval"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["v1", "v2"], vectors=np.eye(2, 12, dtype="float32") * 3)
    np.savez(d / "seed-youtube-clap.npz", ids=["v3"], vectors=np.ones((1, 12), "float32"))


def test_full_plus_pool_appends_new_keys_with_zero_occurrences(data):
    _write_pool(data)
    full = load_catalog("full", data=data, expect_total=4)
    s = load_catalog("full+pool", data=data, expect_total=4)
    assert s.ids == full.ids + ["yt:v1", "yt:v2", "yt:v3"]
    assert s.keys[:4] == full.keys and s.keys[4:] == ["yt:v1", "yt:v2", "yt:v3"]
    assert s.occurrences.tolist() == [7, 0, 2, 0, 0, 0, 0]
    assert s.vectors.shape == (7, 12) and s.row_of["yt:v3"] == 6
    np.testing.assert_allclose(np.linalg.norm(s.vectors, axis=1), 1, atol=1e-5)


def test_full_plus_pool_skips_keys_already_in_full(data, monkeypatch):
    from evaluation import catalog_store as cs
    _write_pool(data)
    real = cs._pool

    def pool_with_clash(root):
        p = real(root)
        p.keys[1] = "mpd:b2"           # a pool row whose key the full catalog already has
        return p
    monkeypatch.setattr(cs, "_pool", pool_with_clash)
    s = load_catalog("full+pool", data=data, expect_total=4)
    assert s.ids[4:] == ["yt:v1", "yt:v3"]


def test_full_plus_pool_hash_covers_both_sources(data):
    import hashlib
    _write_pool(data)
    h = catalog_hash("full+pool", data)
    parts = [data / "serving" / "index" / "catalog.json", data / "ytm-eval" / "clap.npz",
             data / "ytm-eval" / "seed-youtube-clap.npz"]
    assert h == hashlib.sha256("\n".join(file_hash(p) for p in parts).encode()).hexdigest()
    np.savez(data / "ytm-eval" / "clap.npz", ids=["v1"], vectors=np.ones((1, 12), "float32"))
    assert catalog_hash("full+pool", data) != h
    assert catalog_hash("full", data) == file_hash(parts[0])
