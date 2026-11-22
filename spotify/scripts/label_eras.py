"""Label every catalog and eval song with a release year/era.

    uv run --group gpu python spotify/scripts/label_eras.py            # full: ~22k Deezer calls, ~50 min at 8 rps
    uv run --group gpu python spotify/scripts/label_eras.py --sample 5 --eval-limit 5 --out /tmp/x   # smoke

Outputs (default $MLIP_DATA/eras, never in git):
    eras.parquet     key, source, catalog_id, video_id, isrc_year, deezer_date, year, era
                     (year = Deezer year if fetched and known, else the ISRC year)
    agreement.json   ISRC-year vs Deezer-year exact / |d|<=1 rates and era confusion matrix
    deezer_dates.jsonl  resumable fetch cache
"""
import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'spotify/src'))
from autoresearch.paths import data_path
from eras import agreement, era_of, fetch_release_dates, isrc_year

SEED = 20261122


def load_rows(snapshot, eval_map):
    """Catalog rows then eval rows as dicts (key, source, ids, isrc, deezer_id)."""
    rows = []
    with sqlite3.connect(snapshot) as db:
        for id_, did, isrc in db.execute('SELECT id, deezer_id, isrc FROM tracks'):
            rows.append(dict(key=f'catalog:{id_}', source='catalog', catalog_id=id_,
                             video_id=None, isrc=isrc, deezer_id=did))
    for vid, rec in json.loads(Path(eval_map).read_text()).items():
        rows.append(dict(key=f'eval:{vid}', source='eval', catalog_id=None, video_id=vid,
                         isrc=rec.get('isrc'), deezer_id=rec.get('deezer_id')))
    return rows


def pick_fetch_ids(rows, sample, eval_limit):
    """Seeded catalog sample plus eval deezer_ids (optionally truncated)."""
    cat = sorted({r['deezer_id'] for r in rows if r['source'] == 'catalog' and r['deezer_id']})
    ev = sorted({r['deezer_id'] for r in rows if r['source'] == 'eval' and r['deezer_id']})
    picked = random.Random(SEED).sample(cat, min(sample, len(cat)))
    return picked + (ev if eval_limit is None else ev[:eval_limit])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', type=Path, default=data_path('eras'))
    ap.add_argument('--snapshot', type=Path, default=data_path('snapshot/tracks.sqlite'))
    ap.add_argument('--eval-map', type=Path, default=data_path('ytm-eval/deezer_map.json'))
    ap.add_argument('--sample', type=int, default=20000, help='catalog deezer_ids to fetch')
    ap.add_argument('--eval-limit', type=int, help='cap eval deezer_ids fetched (default all)')
    ap.add_argument('--rps', type=float, default=8.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.snapshot, args.eval_map)
    dates = fetch_release_dates(pick_fetch_ids(rows, args.sample, args.eval_limit),
                                args.out / 'deezer_dates.jsonl', rps=args.rps)
    df = pd.DataFrame(rows)
    df['isrc_year'] = df.isrc.map(isrc_year).astype('Int64')
    df['deezer_date'] = df.deezer_id.map(lambda i: dates.get(int(i)) if pd.notna(i) else None)
    df['deezer_year'] = pd.to_numeric(df.deezer_date.str[:4], errors='coerce').astype('Int64')
    df['year'] = df.deezer_year.fillna(df.isrc_year).astype('Int64')
    df['era'] = df.year.map(lambda y: era_of(None if pd.isna(y) else int(y)))
    (args.out / 'agreement.json').write_text(json.dumps(
        agreement(df.astype({'isrc_year': 'float64', 'deezer_year': 'float64'})), indent=2))
    df[['key', 'source', 'catalog_id', 'video_id', 'isrc_year', 'deezer_date', 'year', 'era']] \
        .to_parquet(args.out / 'eras.parquet', index=False)
    print(df.era.value_counts(dropna=False).to_string())


if __name__ == '__main__':
    main()
