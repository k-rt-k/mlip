"""Tests for the MPD playlist reader and popularity loader."""
import json
import sqlite3
import zipfile

import pytest

from evaluation.mpd_playlists import Playlist, iter_playlists, occurrences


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


def test_occurrences(tmp_path):
    db = tmp_path / "catalog.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE tracks(id TEXT, occurrences INTEGER)")
    con.executemany("INSERT INTO tracks VALUES(?,?)", [("A", 3), ("B", 1)])
    con.commit()
    con.close()
    assert occurrences(db) == {"A": 3, "B": 1}
