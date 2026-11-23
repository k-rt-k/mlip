"""Release-era labels: ISRC-derived year (offline) and Deezer release dates (fetched, cached)."""
import json
import time
from pathlib import Path
from typing import Iterable

from evaluation.recordings import ISRC_RE

ERAS = (("<=2009", None, 2009), ("2010-13", 2010, 2013), ("2014-17", 2014, 2017),
        ("2018-20", 2018, 2020), ("2021+", 2021, None))
NOT_FOUND = 800  # Deezer code for an unknown track: permanent, so cached as None
ATTEMPTS = 3


def _deezer():
    """The Deezer client module, imported lazily so `era_of` works without it (package or top-level path)."""
    try:
        from spotify.src import deezer
    except ImportError:
        import deezer
    return deezer


def isrc_year(isrc, *, max_year=2026):
    """Registration year from the ISRC's YY field; two-digit years in the future map to 19YY."""
    norm = str(isrc or '').replace('-', '').strip().upper()
    if not ISRC_RE.fullmatch(norm):
        return None
    yy = int(norm[5:7])
    return 2000 + yy if 2000 + yy <= max_year else 1900 + yy


def era_of(year):
    """Era label containing `year` (None -> None)."""
    if year is None:
        return None
    for label, lo, hi in ERAS:
        if (lo is None or year >= lo) and (hi is None or year <= hi):
            return label


def parse_date(body):
    """First non-empty of track/album release_date; '0000-00-00' means unknown."""
    for value in (body.get('release_date'), (body.get('album') or {}).get('release_date')):
        if value and value != '0000-00-00':
            return value
    return None


def _load(cache):
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row['id']] = row['date']
    return done


def _fetch_one(session, deezer_id):
    """Release date, or raise LookupError after repeated Deezer errors (not cached)."""
    for _ in range(ATTEMPTS):
        body = session.get(f'{_deezer().API}/track/{deezer_id}', timeout=30).json()
        error = body.get('error')
        if not error:
            return parse_date(body)
        if error.get('code') == NOT_FOUND:
            return None
        session.limiter.cool_down(5)
        time.sleep(1)
    raise LookupError(deezer_id)


def fetch_release_dates(deezer_ids: Iterable[int], cache: Path, *, rps=8.0, session=None):
    """{deezer_id: date|None}; appends to a JSONL cache so reruns skip fetched IDs."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if session is None:
        d = _deezer()
        session = d.LimitedSession(d.RateLimiter(rps))
    done = _load(cache)
    out = {}
    with cache.open('a') as f:
        for i in deezer_ids:
            i = int(i)
            if i not in done:
                try:
                    done[i] = _fetch_one(session, i)
                except LookupError:
                    out[i] = None
                    continue
                f.write(json.dumps({'id': i, 'date': done[i]}) + '\n')
                f.flush()
            out[i] = done[i]
    return out


def agreement(df):
    """ISRC-year vs Deezer-year agreement on rows having both, plus an era confusion matrix."""
    both = df.dropna(subset=['isrc_year', 'deezer_year'])
    diff = (both.isrc_year - both.deezer_year).abs()
    confusion = {}
    for a, b in zip(both.isrc_year.map(era_of), both.deezer_year.map(era_of)):
        row = confusion.setdefault(a, {})
        row[b] = row.get(b, 0) + 1
    n = len(both)
    return {'n': n, 'exact': float((diff == 0).mean()) if n else None,
            'within1': float((diff <= 1).mean()) if n else None,
            'confusion': confusion, 'rows': 'isrc era', 'cols': 'deezer era'}
