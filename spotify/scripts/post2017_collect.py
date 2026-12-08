"""Collect post-2017 CLAP embeddings from the pipeline output into the catalog extension.

Reads `mpd_pipeline.py` chunk checkpoints (shard-*/chunk-*.json + .npz; run with --min-isrc-year 2018 and
--exclude-isrcs over post2017_candidates.py output), fetches each embedded track's Deezer release date
(`eras.fetch_release_dates`, resumable cache), and keeps songs whose ISRC year AND Deezer year are both
>= --min-year (drops reissues and re-registrations), one row per ISRC.

Outputs (default $MLIP_DATA/post2017/):
  clap.npz       ids (candidate id), vectors (512, L2-normalised), isrc, artist, title, deezer_id, song_id
                 (YouTube Music id), year: read by `evaluation.catalog_store` kinds "*+post2017"
  eras.parquet   key (isrc:...), catalog_id, isrc_year, deezer_date: read by `evaluation.era_lookup`
  collect.json   status counts (strict match, era filter, reissue filter) and per-year counts

    python spotify/scripts/post2017_collect.py --pipeline-out <dir with shard-*/> [--rps 8]
"""
import argparse
import collections
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'spotify/src'))
sys.path.insert(0, str(REPO / 'spotify/scripts'))
from autoresearch.paths import data_path  # noqa: E402
from embed import load_existing  # noqa: E402
from eras import fetch_release_dates, isrc_year  # noqa: E402


def read_chunks(out_dir: Path):
    """(embedded results with vectors, status counts) over every chunk checkpoint."""
    rows, counts = [], collections.Counter()
    for evidence in sorted(out_dir.glob('shard-*-of-2/chunk-*.json')):
        info = json.loads(evidence.read_text())
        vectors = load_existing(evidence.with_suffix('.npz')) if evidence.with_suffix('.npz').exists() else {}
        for r in info['results']:
            counts[r['status']] += 1
            if r['status'] == 'embedded' and r['id'] in vectors:
                rows.append({**r, 'vector': np.asarray(vectors[r['id']], dtype=np.float32)})
    return rows, counts


def keep(rows, dates, min_year):
    """Rows with ISRC and Deezer years >= min_year, first per ISRC (sorted by candidate id)."""
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: r['id']):
        isrc = r['isrc'].upper()
        date = dates.get(int(r['deezer_id']))
        dy = int(date[:4]) if date else None
        if isrc in seen or (isrc_year(isrc) or 0) < min_year or dy is None or dy < min_year:
            continue
        seen.add(isrc)
        out.append({**r, 'isrc': isrc, 'deezer_date': date, 'year': dy})
    return out


def song_ids(candidates: Path, ids):
    db = sqlite3.connect(f'file:{candidates}?mode=ro', uri=True)
    m = dict(db.execute('SELECT id, song_id FROM sources'))
    return [m.get(i, '') for i in ids]


def write(kept, out: Path, candidates: Path):
    out.mkdir(parents=True, exist_ok=True)
    ids = [r['id'] for r in kept]
    tmp = out / 'clap.part.npz'
    np.savez(tmp, ids=np.array(ids), vectors=np.stack([r['vector'] for r in kept]).astype('float32'),
             isrc=np.array([r['isrc'] for r in kept]), artist=np.array([r['artist'] for r in kept]),
             title=np.array([r['title'] for r in kept]), deezer_id=np.array([int(r['deezer_id']) for r in kept]),
             song_id=np.array(song_ids(candidates, ids)), year=np.array([r['year'] for r in kept]))
    tmp.replace(out / 'clap.npz')
    pd.DataFrame({'key': [f"isrc:{r['isrc']}" for r in kept], 'catalog_id': [f'p17:{i}' for i in ids],
                  'isrc_year': [isrc_year(r['isrc']) for r in kept],
                  'deezer_date': [r['deezer_date'] for r in kept]}).to_parquet(out / 'eras.parquet')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline-out', type=Path, required=True)
    p.add_argument('--out', type=Path, default=data_path('post2017'))
    p.add_argument('--candidates', type=Path, default=None, help='default: <out>/candidates.sqlite')
    p.add_argument('--min-year', type=int, default=2018)
    p.add_argument('--rps', type=float, default=8.0)
    a = p.parse_args(argv)
    rows, counts = read_chunks(a.pipeline_out)
    dates = fetch_release_dates(sorted({int(r['deezer_id']) for r in rows}), a.out / 'deezer_dates.jsonl', rps=a.rps)
    kept = keep(rows, dates, a.min_year)
    write(kept, a.out, a.candidates or a.out / 'candidates.sqlite')
    summary = {'statuses': dict(counts), 'embedded': len(rows), 'kept': len(kept),
               'dropped_deezer_date_missing': sum(dates.get(int(r['deezer_id'])) is None for r in rows),
               'by_year': dict(sorted(collections.Counter(r['year'] for r in kept).items())), 'min_year': a.min_year}
    (a.out / 'collect.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
