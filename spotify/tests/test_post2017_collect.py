import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('post2017_collect', SCRIPTS / 'post2017_collect.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def _vec(i):
    v = np.zeros(512, np.float32); v[i] = 1
    return v


def _chunks(root):
    d = root / 'shard-0-of-2'; d.mkdir(parents=True)
    results = [{'id': 'aa', 'status': 'embedded', 'isrc': 'USNEW1900001', 'deezer_id': 1, 'artist': 'A', 'title': 'x'},
               {'id': 'bb', 'status': 'embedded', 'isrc': 'USNEW1900002', 'deezer_id': 2, 'artist': 'B', 'title': 'y'},
               {'id': 'cc', 'status': 'embedded', 'isrc': 'usnew1900001', 'deezer_id': 3, 'artist': 'C', 'title': 'z'},
               {'id': 'dd', 'status': 'out_of_era', 'isrc': 'GBOLD0600001', 'deezer_id': 4},
               {'id': 'ee', 'status': 'no_strict_match'}]
    (d / 'chunk-000000.json').write_text(json.dumps({'ids': [r['id'] for r in results], 'results': results}))
    np.savez(d / 'chunk-000000.npz', ids=np.array(['aa', 'bb', 'cc']), vectors=np.stack([_vec(0), _vec(1), _vec(2)]))


def test_read_and_keep(tmp_path):
    _chunks(tmp_path)
    rows, counts = C.read_chunks(tmp_path)
    assert counts == {'embedded': 3, 'out_of_era': 1, 'no_strict_match': 1} and len(rows) == 3
    kept = C.keep(rows, {1: '2019-05-01', 2: '2015-01-01', 3: '2019-02-02'}, 2018)
    assert [r['id'] for r in kept] == ['aa']            # bb: Deezer date is a pre-2018 release; cc: same ISRC
    assert C.keep(rows, {1: None}, 2018) == []          # unknown Deezer date is dropped


def test_write_is_readable_by_catalog_store(tmp_path):
    from evaluation.catalog_store import _post2017
    _chunks(tmp_path / 'pipe')
    rows, _ = C.read_chunks(tmp_path / 'pipe')
    kept = C.keep(rows, {1: '2019-05-01', 2: '2020-01-01'}, 2018)
    db = sqlite3.connect(tmp_path / 'cand.sqlite')
    db.execute('CREATE TABLE sources (id TEXT, song_id TEXT, source TEXT, views REAL, chart_first_date TEXT)')
    db.execute("INSERT INTO sources VALUES ('aa', 'yt-a', 'laion_disco', 1, NULL)"); db.commit(); db.close()
    C.write(kept, tmp_path / 'post2017', tmp_path / 'cand.sqlite')
    store, keys = _post2017(tmp_path)
    assert store.ids == ['p17:aa', 'p17:bb'] and keys == ['isrc:USNEW1900001', 'isrc:USNEW1900002']
    with np.load(tmp_path / 'post2017' / 'clap.npz') as d:
        assert list(d['song_id']) == ['yt-a', ''] and list(d['year']) == [2019, 2020]
    import pandas as pd
    e = pd.read_parquet(tmp_path / 'post2017' / 'eras.parquet')
    assert list(e.key) == keys and list(e.isrc_year) == [2019, 2019]
