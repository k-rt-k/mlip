"""Catalog store tests on a tiny fake index (never the real 1M-track one)."""
import json
import sqlite3

import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore, load_catalog
from evaluation_app.retrieval_service import build_lookup
from retrieval import EmbeddingCatalog, IndexConfig, RetrievalIndex

ROWS = [("a1", "Alpha", "Ann", 100, "USAAA0000001"), ("b2", "Beta", "Bob", 200, None),
        ("c3", "Gamma", "Cy", 300, "us-aaa-0000003"), ("d4", "Delta", "Di", 150, "")]
OCC = {"a1": 7, "c3": 2}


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
    con = sqlite3.connect(tmp_path / "mpd" / "catalog.sqlite")
    con.execute("CREATE TABLE tracks (id TEXT, occurrences INTEGER)")
    con.executemany("INSERT INTO tracks VALUES (?,?)", OCC.items())
    con.commit(); con.close()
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
    (data / "splits" / "v1").mkdir(parents=True)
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
