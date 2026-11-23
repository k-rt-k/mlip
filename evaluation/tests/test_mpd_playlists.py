"""Tests for the MPD playlist reader and popularity loader."""
import json
import zipfile

import numpy as np
import pytest

from autoresearch.provenance import file_hash
from evaluation.mpd_playlists import (Playlist, count_occurrences, iter_playlists, iter_train_playlists,
                                      load_exclude_pids)


def _pl(pid, uris, name="n", modified_at=5):
    return {"pid": pid, "name": name, "modified_at": modified_at,
            "tracks": [{"track_uri": f"spotify:track:{u}"} for u in uris]}


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        # Written out of order to check sorted slice order.
        z.writestr("data/mpd.slice.1000-1999.json",
                   json.dumps({"playlists": [_pl(1000, ["C"], "late", 9)]}))
        z.writestr("data/mpd.slice.0-999.json",
                   json.dumps({"playlists": [_pl(0, ["A", "B", "A"], "first", 7), _pl(1, ["B"])]}))
        z.writestr("data/readme.txt", "ignored")
    return path


def test_order_and_prefix_stripping(archive):
    pls = list(iter_playlists(archive))
    assert [p.pid for p in pls] == [0, 1, 1000]
    assert pls[0] == Playlist(0, "first", ("A", "B", "A"), 7)
    assert pls[2].track_ids == ("C",)


def test_slices_filter(archive):
    pls = list(iter_playlists(archive, slices=["data/mpd.slice.1000-1999.json"]))
    assert [p.pid for p in pls] == [1000]


def _splits(tmp_path, exclude, *, corrupt=False):
    d = tmp_path / "splits"
    d.mkdir(exist_ok=True)
    (d / "exclude_pids.json").write_text(json.dumps(sorted(exclude)))
    h = file_hash(d / "exclude_pids.json")
    (d / "SPLITS.json").write_text(json.dumps({"files": {"exclude_pids.json": "0" * 64 if corrupt else h}}))
    return d


def test_train_playlists_exclude_dev_and_test(archive, tmp_path):
    d = _splits(tmp_path, {1, 1000})       # e.g. 1 in dev, 1000 in test
    assert [p.pid for p in iter_train_playlists(archive, splits_dir=d)] == [0]
    assert load_exclude_pids(d) == {1, 1000}


def test_train_playlists_refuse_hash_mismatch(archive, tmp_path):
    d = _splits(tmp_path, {1}, corrupt=True)
    with pytest.raises(ValueError, match="exclude_pids"):
        iter_train_playlists(archive, splits_dir=d)


def test_train_playlists_refuse_missing_files(archive, tmp_path):
    d = _splits(tmp_path, {1})
    (d / "exclude_pids.json").unlink()
    with pytest.raises(FileNotFoundError):
        iter_train_playlists(archive, splits_dir=d)
    d = _splits(tmp_path, {1})
    (d / "SPLITS.json").unlink()
    with pytest.raises(FileNotFoundError):
        iter_train_playlists(archive, splits_dir=d)


def test_count_occurrences_counts_every_entry_like_build_catalog(archive, tmp_path):
    d = _splits(tmp_path, {1})
    got = count_occurrences(iter_train_playlists(archive, splits_dir=d), ["C", "B", "A", "Z"])
    assert got.dtype == np.int64 and got.tolist() == [1, 1, 2, 0]   # A twice (duplicate kept); B only in pid 0
