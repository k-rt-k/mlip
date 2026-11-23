"""Train-matrix tests on a tiny synthetic archive (never the real one)."""
import json
import zipfile

import numpy as np
import pytest

from autoresearch.provenance import file_hash
from evaluation.mpd_playlists import iter_train_playlists, load_exclude_pids
from evaluation.train_matrix import build_train_matrix, load_train_matrix

IDS = ["a1", "b2", "c3", "d4"]


def _pl(pid, name, tracks):
    return {"pid": pid, "name": name, "modified_at": pid * 10,
            "tracks": [{"track_uri": f"spotify:track:{t}"} for t in tracks]}


@pytest.fixture
def data(tmp_path):
    pls = [_pl(1, "x", ["a1"] * 4 + ["c3"]), _pl(2, "ünï y", ["a1", "c3", "zz"]),
           _pl(9, "held", ["b2"] * 5 + ["a1"]), _pl(3, "", ["zz"])]
    (tmp_path / "mpd").mkdir()
    with zipfile.ZipFile(tmp_path / "mpd" / "archive.zip", "w") as z:
        z.writestr("data/mpd.slice.0-999.json", json.dumps({"playlists": pls}))
    sp = tmp_path / "splits" / "v1"
    sp.mkdir(parents=True)
    (sp / "exclude_pids.json").write_text("[9]")
    (sp / "SPLITS.json").write_text(json.dumps({"files": {"exclude_pids.json": file_hash(sp / "exclude_pids.json")}}))
    return tmp_path


def test_build_binary_aligned_and_excludes_heldout(data):
    m = build_train_matrix(IDS, data=data)
    assert m.X.shape == (3, 4) and m.X.dtype == np.float32
    assert m.pids.tolist() == [1, 2, 3] and m.pids.dtype == np.int64
    assert m.titles == ["x", "ünï y", ""] and m.modified_at.tolist() == [10, 20, 30]
    assert m.X.toarray().tolist() == [[1, 0, 1, 0], [1, 0, 1, 0], [0, 0, 0, 0]]
    assert not set(m.pids.tolist()) & load_exclude_pids(data / "splits" / "v1")


def test_column_sums_equal_dedup_counts(data):
    m = build_train_matrix(IDS, data=data)
    want = [sum(i in set(p.track_ids) for p in iter_train_playlists(
        data / "mpd" / "archive.zip", splits_dir=data / "splits" / "v1")) for i in IDS]
    assert np.asarray(m.X.sum(axis=0)).ravel().tolist() == want


def test_item_users_memoised_transpose(data):
    m = build_train_matrix(IDS, data=data)
    t = m.item_users()
    assert t.shape == (4, 3) and (t != m.X.T).nnz == 0 and m.item_users() is t


def test_columns_slices_copy(data):
    m = build_train_matrix(IDS, data=data)
    s = m.columns([2, 0])
    assert s.X.shape == (3, 2) and s.X.toarray().tolist() == [[1, 1], [1, 1], [0, 0]]
    assert s.titles == m.titles and s.pids.tolist() == m.pids.tolist()


def test_cache_roundtrip_and_invalidation(data):
    m = load_train_matrix(IDS, data=data)
    files = sorted((data / "cache").glob("train-matrix-*.npz"))
    assert len(files) == 1 and files[0].stat().st_mode & 0o777 == 0o644
    # Poison the cache: a hit must return it unchanged, a stale stamp must rebuild.
    again = load_train_matrix(IDS, data=data)
    assert again.titles == m.titles and (again.X != m.X).nnz == 0
    with zipfile.ZipFile(data / "mpd" / "archive.zip", "a") as z:
        z.writestr("data/mpd.slice.1000-1999.json", json.dumps({"playlists": [_pl(5, "new", ["d4"])]}))
    rebuilt = load_train_matrix(IDS, data=data)
    assert rebuilt.pids.tolist() == [1, 2, 3, 5] and rebuilt.X[3, 3] == 1
    other = load_train_matrix(["c3", "a1"], data=data)   # different id list => different cache file
    assert other.X.shape == (4, 2)


def test_refuse_unverified_exclude(data):
    (data / "splits" / "v1" / "exclude_pids.json").write_text("[]")
    with pytest.raises(ValueError):
        load_train_matrix(IDS, data=data)


# --- verified preload (serving: no archive, no splits) ---
import shutil  # noqa: E402

from evaluation import train_matrix as tm  # noqa: E402
from evaluation.train_matrix import (  # noqa: E402
    cache_stamp, check_train_stamp, clear_preloaded, preload_train_cache, train_stamp)


@pytest.fixture
def served(data):
    """Cache built from the archive, then archive and splits deleted; registry empty before and after."""
    clear_preloaded()
    built = load_train_matrix(IDS, data=data)
    shutil.rmtree(data / "mpd"); shutil.rmtree(data / "splits")
    yield data, built
    clear_preloaded()


class _Store:
    ids = IDS


def test_preload_without_archive_or_splits(served):
    data, built = served
    m = preload_train_cache(IDS, data=data)
    assert (m.X != built.X).nnz == 0 and m.titles == built.titles and m.pids.tolist() == built.pids.tolist()


def test_preload_wrong_ids_raises(served):
    data, _ = served
    with pytest.raises(FileNotFoundError):
        preload_train_cache(IDS[:3], data=data)   # no cache for these ids: never built from the archive
    stamp_path = next((data / "cache").glob("train-matrix-*.json"))
    stamp = json.loads(stamp_path.read_text()); stamp["ids_sha256"] = "0" * 64
    stamp_path.write_text(json.dumps(stamp))
    with pytest.raises(ValueError):
        preload_train_cache(IDS, data=data)


def test_load_train_matrix_returns_preloaded_object(served):
    data, _ = served
    m = preload_train_cache(IDS, data=data)
    assert load_train_matrix(IDS, data=data) is m   # no archive on disk


def test_stamp_helpers_honour_registry(served):
    data, _ = served
    preload_train_cache(IDS, data=data)
    stamp = cache_stamp(IDS)
    ck = train_stamp(_Store())
    assert ck == {**stamp, "n_ids": 4}
    check_train_stamp(ck, _Store(), "ck")
    with pytest.raises(RuntimeError):
        check_train_stamp({**ck, "archive_sha256": "bad"}, _Store(), "ck")


def test_registry_isolated_by_clear(served):
    data, _ = served
    preload_train_cache(IDS, data=data)
    clear_preloaded()
    assert not tm._PRELOADED
    with pytest.raises(FileNotFoundError):   # real cache file read again: still present; archive absent
        load_train_matrix(IDS, data=data)
