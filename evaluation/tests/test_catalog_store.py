"""Catalog store tests on a tiny fake index (never the real 1M-track one)."""
import json
import sqlite3
import zipfile

import numpy as np
import pytest

from autoresearch.provenance import file_hash
from evaluation.catalog_store import (
    CatalogStore, catalog_hash, load_catalog, load_occurrences_cache, store_from_parts, train_occurrences)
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


def test_cache_and_stamp_writes_are_atomic(data, monkeypatch):
    """The 2 GB vector cache and the stamp files go through tmp + rename (no torn reads)."""
    import evaluation.catalog_store as cs
    saved, texts = [], []
    real_save, real_text = cs._atomic_save, cs._atomic_write_text
    monkeypatch.setattr(cs, "_atomic_save", lambda path, arr: (saved.append(path.name), real_save(path, arr)))
    monkeypatch.setattr(cs, "_atomic_write_text",
                        lambda path, text: (texts.append(path.name), real_text(path, text)))
    load_catalog("full", data=data, expect_total=4)
    assert "catalog-full.npy" in saved and "occurrences-train.npy" in saved
    assert {"catalog-full.npy.sha256", "occurrences-train.json"} <= set(texts)
    assert not list((data / "cache").glob("*.tmp"))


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


def trk(vid, title, artist, dur=100):
    return {"video_id": vid, "title": title, "artists": [artist], "duration_seconds": dur}


@pytest.fixture
def pool_files(data):
    """Pool of 5 clips keyed by the real ytm_test keyer: v1 deezer-ISRC in full, v2 deezer-ISRC not in full,
    v3 no metadata/match (yt key), v4 title-match to full's b2, v5 same new ISRC as v2."""
    d = data / "ytm-eval"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["v1", "v2", "v3"], vectors=np.eye(3, 12, dtype="float32") * 3)
    np.savez(d / "seed-youtube-clap.npz", ids=["v4", "v5"], vectors=np.ones((2, 12), "float32"))
    (d / "deezer_map.json").write_text(json.dumps({
        "v1": {"status": "matched", "isrc": "USAAA0000001"}, "v2": {"status": "matched", "isrc": "USNEW0000009"},
        "v5": {"status": "matched", "isrc": "USNEW0000009"}}))
    (data / "ds.json").write_text(json.dumps({"examples": [
        {"seed_tracks": [trk("v1", "x", "y"), trk("v4", "Beta", "Bob", 200)], "held_out_tracks": [trk("v2", "q", "r")]}]}))
    (data / "ref.json").write_text(json.dumps({"prompts": [{"song_support": {"s": {"track": trk("v5", "z", "w")}}}]}))
    return {"dataset": data / "ds.json", "references": data / "ref.json"}


def test_full_plus_pool_uses_ytm_keyer_and_dedups_against_full(data, pool_files):
    full = load_catalog("full", data=data, expect_total=4)
    s = load_catalog("full+pool", data=data, expect_total=4, **pool_files)
    assert s.ids == full.ids + ["yt:v2", "yt:v3"]          # v1, v4 already in full; v5 repeats v2's key
    assert s.keys == full.keys + ["isrc:USNEW0000009", "yt:v3"]
    assert s.occurrences.tolist() == [7, 0, 2, 0, 0, 0]
    assert s.vectors.shape == (6, 12) and s.row_of["yt:v2"] == 4
    np.testing.assert_allclose(np.linalg.norm(s.vectors, axis=1), 1, atol=1e-5)


def test_full_plus_pool_hash_covers_pool_and_key_inputs(data, pool_files):
    import hashlib
    h = catalog_hash("full+pool", data, **pool_files)
    parts = [data / "serving" / "index" / "catalog.json", data / "ytm-eval" / "clap.npz",
             data / "ytm-eval" / "seed-youtube-clap.npz", data / "ytm-eval" / "deezer_map.json",
             data / "serving" / "evaluation-app-lookup.sqlite", pool_files["dataset"], pool_files["references"]]
    assert h == hashlib.sha256("\n".join(file_hash(p) for p in parts).encode()).hexdigest()
    for p in parts[1:]:                                    # each pool/key input changes the hash
        old = p.read_bytes()
        p.write_bytes(old + b" ")
        assert catalog_hash("full+pool", data, **pool_files) != h, p.name
        p.write_bytes(old)
    assert catalog_hash("full", data) == file_hash(parts[0])


def test_full_plus_pool_hash_none_without_pool(data, pool_files):
    for n in ("clap.npz", "seed-youtube-clap.npz"):
        (data / "ytm-eval" / n).unlink()
    assert catalog_hash("full+pool", data, **pool_files) is None


def test_default_key_inputs_resolve_against_repo_not_cwd(tmp_path, monkeypatch):
    from evaluation.pool_keys import REPO, key_input_files
    monkeypatch.chdir(tmp_path)
    ds, refs = key_input_files(tmp_path)[2:]
    assert ds.is_absolute() and ds.is_relative_to(REPO) and refs.is_relative_to(REPO)


@pytest.fixture
def post2017_file(data):
    """3 post-2017 rows: p1 new ISRC, p2 ISRC already in full (a1), p3 same new ISRC as the pool's v2."""
    d = data / "post2017"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["p1", "p2", "p3"], vectors=np.full((3, 12), 2, "float32"),
             isrc=["USNEW1800001", "USAAA0000001", "USNEW0000009"], artist=["Pa", "Pb", "Pc"])
    return d / "clap.npz"


def test_full_plus_post2017_appends_new_recordings(data, post2017_file):
    full = load_catalog("full", data=data, expect_total=4)
    s = load_catalog("full+post2017", data=data, expect_total=4)
    assert s.ids == full.ids + ["p17:p1", "p17:p3"]                 # p2's ISRC is already in full
    assert s.keys == full.keys + ["isrc:USNEW1800001", "isrc:USNEW0000009"]
    assert s.artists[-2:] == ["Pa", "Pc"] and s.occurrences[-2:].tolist() == [0, 0]
    np.testing.assert_allclose(np.linalg.norm(s.vectors, axis=1), 1, atol=1e-5)


def test_full_plus_pool_plus_post2017_keeps_pool_first(data, pool_files, post2017_file):
    fp = load_catalog("full+pool", data=data, expect_total=4, **pool_files)
    s = load_catalog("full+pool+post2017", data=data, expect_total=4, **pool_files)
    assert s.ids == fp.ids + ["p17:p1"]                             # p3 repeats pool v2's key


def test_post2017_hashes(data, pool_files, post2017_file):
    import hashlib
    full = catalog_hash("full", data)
    h = catalog_hash("full+post2017", data)
    assert h == hashlib.sha256(f"{full}\n{file_hash(post2017_file)}".encode()).hexdigest()
    hp = catalog_hash("full+pool+post2017", data, **pool_files)
    fp = catalog_hash("full+pool", data, **pool_files)
    assert hp == hashlib.sha256(f"{fp}\n{file_hash(post2017_file)}".encode()).hexdigest()
    post2017_file.unlink()
    assert catalog_hash("full+post2017", data) is None


def test_store_from_parts_matches_full(data):
    ids = ["a1", "b2", "c3", "d4"]
    full = load_catalog("full", data=data, expect_total=4)
    s = store_from_parts(ids, full.vectors, data / "serving" / "evaluation-app-lookup.sqlite", full.occurrences)
    assert s.keys == full.keys and s.artists == full.artists and s.row_of == full.row_of
    assert s.vectors is full.vectors and s.occurrences.tolist() == [7, 0, 2, 0]


def test_load_occurrences_cache_happy_and_mismatch(data):
    ids = ["a1", "b2", "c3", "d4"]
    train_occurrences(ids, data=data)
    import shutil
    shutil.rmtree(data / "mpd"); shutil.rmtree(data / "splits")   # no archive access
    assert load_occurrences_cache(ids, data=data).tolist() == [7, 0, 2, 0]
    with pytest.raises(ValueError):
        load_occurrences_cache(ids[:2], data=data)


@pytest.fixture
def p17test_file(data, post2017_file):
    """2 test-set rows: t1 a new ISRC, t2 the same ISRC as post-2017 row p1 (already in the base)."""
    d = data / "post2017" / "testset"
    d.mkdir()
    np.savez(d / "clap.npz", ids=["t1", "t2"], vectors=np.full((2, 12), 3, "float32"),
             isrc=["USTST2200001", "USNEW1800001"], artist=["Ta", "Tb"])
    return d / "clap.npz"


def test_full_plus_post2017_plus_p17test_appends_new_recordings(data, p17test_file):
    base = load_catalog("full+post2017", data=data, expect_total=4)
    s = load_catalog("full+post2017+p17test", data=data, expect_total=4)
    assert s.ids == base.ids + ["p17t:t1"]                          # t2's ISRC is already a post-2017 row
    assert s.keys[-1] == "isrc:USTST2200001" and s.occurrences[-1] == 0 and s.artists[-1] == "Ta"


def test_p17test_hash_chains_on_its_base(data, p17test_file):
    import hashlib
    base = catalog_hash("full+post2017", data)
    assert catalog_hash("full+post2017+p17test", data) == hashlib.sha256(
        f"{base}\n{file_hash(p17test_file)}".encode()).hexdigest()
    p17test_file.unlink()
    assert catalog_hash("full+post2017+p17test", data) is None


def test_appended_row_prefixes_cover_every_extension():
    from evaluation.catalog_store import EXTENSIONS
    from evaluation.train_matrix import APPENDED_ROW_PREFIXES
    assert {p + ":" for _, p in EXTENSIONS.values()} | {"yt:"} == set(APPENDED_ROW_PREFIXES)
