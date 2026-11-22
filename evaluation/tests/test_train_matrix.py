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
