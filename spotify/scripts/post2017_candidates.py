"""Candidate songs for the post-2017 catalog extension (temporal study), as a pipeline catalog sqlite.

Sources:
  LAION-DISCO-12M (Hugging Face `laion/LAION-DISCO-12M`, Apache-2.0): 12.3M YouTube Music songs with
    artist, title, album, duration and play counts, but no release year.
  Spotify Charts (Kaggle `dhruvildave/spotify-charts`, optional `--charts`): daily Top 200 / Viral 50,
    2017-2021. Raw charts.csv or a per-song summary with `first_date`; songs first charting 2018+ are
    joined to LAION-DISCO on normalised artist+title for their duration, and always kept.

Songs already in the MPD catalog (normalised artist+title over all 2.26M MPD tracks) are dropped; a
seeded uniform sample of the rest (play count >= --min-views) fills up to --n. Release year is unknown
here: `mpd_pipeline.py --min-isrc-year 2018` keeps only strict Deezer matches with a 2018+ ISRC (~1/3 of
candidates in a 300-song probe), and `--exclude-isrcs` drops recordings already in the catalog.

Output (default $MLIP_DATA/post2017/): candidates.sqlite (`tracks` in the MPD catalog schema; id = hex of
the YouTube song id, which the pipeline requires to be alphanumeric; `sources` has song_id, source, views,
chart_first_date), catalog-isrcs.txt, candidates.json (survey counts).

    python spotify/scripts/post2017_candidates.py [--charts charts.csv] [--n 330000]
"""
import argparse
import glob
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'spotify/src'))
from autoresearch.paths import data_path  # noqa: E402
from mpd import normalise  # noqa: E402

UNITS = {'': 1, 'K': 1e3, 'M': 1e6, 'B': 1e9}
CHART_START = '2018-01-01'


def parse_views(text) -> float:
    """'945K plays' -> 945000.0; unparseable -> 0."""
    m = re.match(r'\s*([\d.]+)\s*([KMB]?)', str(text or ''))
    return float(m.group(1)) * UNITS[m.group(2)] if m else 0.0


def song_id_hex(song_id: str) -> str:
    return song_id.encode().hex()


def load_disco(paths) -> pd.DataFrame:
    cols = ['song_id', 'title', 'artist_names', 'album_name', 'views', 'duration']
    d = pd.concat(pd.read_parquet(p, columns=cols) for p in paths)
    d = d[d.artist_names.map(len) > 0]
    d = d.assign(artist=d.artist_names.map(lambda a: a[0]), views=d.views.map(parse_views))
    return d.drop(columns='artist_names')


def with_keys(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(a=d.artist.map(normalise), t=d.title.map(normalise))


def chart_songs(path) -> pd.DataFrame:
    """Per-song (artist, title, first_date) from raw charts.csv or a per-song summary."""
    head = pd.read_csv(path, nrows=0).columns
    if 'first_date' in head:
        c = pd.read_csv(path, usecols=['title', 'artist', 'first_date'])
    else:
        parts = [g.groupby(['title', 'artist'], as_index=False)['date'].min()
                 for g in pd.read_csv(path, usecols=['title', 'artist', 'date'], chunksize=2_000_000)]
        c = pd.concat(parts).groupby(['title', 'artist'], as_index=False)['date'].min()
        c = c.rename(columns={'date': 'first_date'})
    c = c.dropna(subset=['title', 'artist'])
    c['artist'] = c.artist.map(lambda s: str(s).split(',')[0].strip())   # first credited artist
    return c


def select(disco, in_mpd_keys, n, *, min_views, charts=None, seed=0):
    """(candidate rows, survey counts). Charts songs (first charting 2018+, joined to DISCO) come first,
    then a seeded uniform sample of DISCO songs with views >= min_views; one row per artist+title, never
    one already in MPD."""
    disco = with_keys(disco)
    disco = disco[(disco.a != '') & (disco.t != '') & disco.duration.between(30, 900)]
    disco = disco.sort_values('views', ascending=False).drop_duplicates(['a', 't'])
    fresh = disco[[k not in in_mpd_keys for k in zip(disco.a, disco.t)]]
    stats = {'disco_songs': int(len(disco)), 'disco_not_in_mpd': int(len(fresh))}
    picked = []
    if charts is not None:
        ch = with_keys(charts)
        stats['chart_songs'] = int(len(ch))
        ch = ch[ch.first_date >= CHART_START].drop_duplicates(['a', 't'])
        stats['chart_songs_2018plus'] = int(len(ch))
        joined = fresh.merge(ch[['a', 't', 'first_date']], on=['a', 't'])
        stats['chart_2018plus_in_disco_not_mpd'] = int(len(joined))
        picked.append(joined.assign(source='spotify_charts').rename(columns={'first_date': 'chart_first_date'}))
    taken = set(zip(picked[0].a, picked[0].t)) if picked else set()
    new = pd.Series([k not in taken for k in zip(fresh.a, fresh.t)], index=fresh.index)
    pool = fresh[(fresh.views >= min_views) & new]
    stats['disco_pool'] = int(len(pool))
    k = max(0, min(n - sum(len(p) for p in picked), len(pool)))
    rows = list(range(len(pool)))
    random.Random(seed).shuffle(rows)
    picked.append(pool.iloc[sorted(rows[:k])].assign(source='laion_disco', chart_first_date=None))
    out = pd.concat(picked, ignore_index=True)
    stats['candidates'] = int(len(out))
    stats['by_source'] = out.source.value_counts().to_dict()
    return out, stats


def write_catalog(rows: pd.DataFrame, path: Path):
    tmp = path.with_suffix('.part')
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("""CREATE TABLE tracks (
                    id TEXT PRIMARY KEY, artist TEXT, title TEXT, album TEXT,
                    duration_ms INTEGER, occurrences INTEGER NOT NULL)""")
    db.execute("CREATE TABLE sources (id TEXT PRIMARY KEY, song_id TEXT, source TEXT, views REAL, chart_first_date TEXT)")
    ids = rows.song_id.map(song_id_hex)
    db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?,0)",
                   zip(ids, rows.artist, rows.title, rows.album_name, rows.duration.astype(int) * 1000))
    db.executemany("INSERT INTO sources VALUES (?,?,?,?,?)",
                   zip(ids, rows.song_id, rows.source, rows.views, rows.chart_first_date))
    db.commit()
    db.close()
    tmp.replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--disco', default=str(data_path('post2017', 'laion-disco', 'data')))
    p.add_argument('--charts', type=Path)
    p.add_argument('--n', type=int, default=330_000)
    p.add_argument('--min-views', type=float, default=1e4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=data_path('post2017'))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    mpd = sqlite3.connect(f"file:{data_path('mpd', 'catalog.sqlite')}?mode=ro", uri=True)
    in_mpd = {(normalise(ar or ''), normalise(t or '')) for ar, t in mpd.execute('SELECT artist, title FROM tracks')}
    lookup = sqlite3.connect(f"file:{data_path('serving', 'evaluation-app-lookup.sqlite')}?mode=ro", uri=True)
    isrcs = sorted({i.upper() for (i,) in lookup.execute('SELECT isrc FROM tracks') if i})
    (a.out / 'catalog-isrcs.txt').write_text('\n'.join(isrcs) + '\n')
    disco = load_disco(sorted(glob.glob(str(Path(a.disco) / '*.parquet'))))
    rows, stats = select(disco, in_mpd, a.n, min_views=a.min_views, seed=a.seed,
                         charts=chart_songs(a.charts) if a.charts else None)
    write_catalog(rows, a.out / 'candidates.sqlite')
    stats.update(catalog_isrcs=len(isrcs), min_views=a.min_views, seed=a.seed, n=a.n)
    (a.out / 'candidates.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
