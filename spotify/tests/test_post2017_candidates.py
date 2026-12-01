import importlib.util
from pathlib import Path
import sqlite3

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
spec = importlib.util.spec_from_file_location('post2017_candidates', SCRIPTS / 'post2017_candidates.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def test_parse_views():
    assert C.parse_views('945K plays') == 945_000
    assert C.parse_views('1.2M plays') == 1_200_000
    assert C.parse_views('37 plays') == 37
    assert C.parse_views(None) == 0


def _disco():
    return pd.DataFrame({'song_id': ['a-1', 'b_2', 'c3', 'd4', 'e5', 'f6'],
                         'title': ['New Song', 'Old Hit', 'Quiet', 'Dup', 'Dup', 'Chart Song'],
                         'artist': ['X', 'Y', 'Z', 'W', 'W', 'V'], 'album_name': ['al'] * 6,
                         'views': [5e4, 1e6, 10, 2e4, 9e4, 1e3], 'duration': [200, 210, 220, 230, 240, 180]})


def test_select_drops_mpd_dups_and_low_views_and_keeps_charts():
    charts = pd.DataFrame({'title': ['Chart Song', 'Old Hit'], 'artist': ['V', 'Y'],
                           'first_date': ['2019-03-01', '2017-02-01']})
    rows, stats = C.select(_disco(), {('y', 'old hit')}, 10, min_views=1e4, charts=charts)
    got = dict(zip(rows.song_id, rows.source))
    assert got == {'f6': 'spotify_charts', 'a-1': 'laion_disco', 'e5': 'laion_disco'}   # e5: most-viewed dup
    assert stats['chart_songs_2018plus'] == 1 and stats['candidates'] == 3


def test_select_is_seeded_and_capped():
    a, _ = C.select(_disco(), set(), 2, min_views=0, seed=1)
    b, _ = C.select(_disco(), set(), 2, min_views=0, seed=1)
    assert len(a) == 2 and list(a.song_id) == list(b.song_id)


def test_write_catalog_uses_alnum_ids(tmp_path):
    rows, _ = C.select(_disco(), set(), 10, min_views=0)
    C.write_catalog(rows, tmp_path / 'c.sqlite')
    db = sqlite3.connect(tmp_path / 'c.sqlite')
    ids = [i for (i,) in db.execute('SELECT id FROM tracks')]
    assert all(i.isalnum() for i in ids) and bytes.fromhex(ids[0]).decode() in set(rows.song_id)
    assert db.execute('SELECT duration_ms, occurrences FROM tracks LIMIT 1').fetchone()[1] == 0
