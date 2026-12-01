"""Deezer 30s preview downloads, keyed by the ISRC every Spotify track carries.

Spotify removed `preview_url` for new apps (Nov 2024). Deezer's public API
resolves by ISRC with no key and covers ~95% of our tracks, recent releases
included, so it is an exact-match join rather than name matching. The clips
are the input to `embeddings.py`.
"""

import json
import time
from pathlib import Path

import requests

from client import unwrap_item
from users import DATA_ROOT, data_dir

ISRC_URL = "https://api.deezer.com/track/isrc:{isrc}"

# Deezer's public API allows 50 requests / 5s per IP (no key, no signup).
# The MP3 itself is served from their CDN and does not count against that.
MIN_INTERVAL = 0.2  # 5 req/s — half the documented ceiling
QUOTA_ERROR = 4     # Deezer reports throttling in the body, not as HTTP 429

# Previews are per-track, not per-user, so all users share one directory.
PREVIEW_DIR = DATA_ROOT / "previews"

_COLLECTIONS = ("top_tracks_short_term", "top_tracks_medium_term",
                "top_tracks_long_term", "saved_tracks", "recently_played")


def track_isrcs(user):
    """id -> {artist, title, isrc, year} for every ISRC-bearing cached track."""
    src = data_dir(user)
    entries = []
    for name in _COLLECTIONS:
        path = src / f"{name}.json"
        if path.exists():
            entries += json.loads(path.read_text())
    playlists = src / "playlist_tracks.json"
    if playlists.exists():
        entries += [e for v in json.loads(playlists.read_text()).values() for e in v]

    tracks = {}
    for entry in entries:
        t = unwrap_item(entry)
        if t and t.get("id") and t.get("external_ids", {}).get("isrc"):
            tracks[t["id"]] = {
                "artist": t["artists"][0]["name"],
                "title": t["name"],
                "isrc": t["external_ids"]["isrc"],
                "year": (t.get("album", {}).get("release_date") or "")[:4],
            }
    return tracks


def preview_url(isrc, session=requests, retries=3):
    """Deezer preview MP3 url for an ISRC, or None when there is no audio.

    Deezer answers for withdrawn tracks too, with an empty preview field.
    Backs off and retries when it reports a quota error.
    """
    for attempt in range(retries):
        body = session.get(ISRC_URL.format(isrc=isrc), timeout=15).json()
        if body.get("error", {}).get("code") != QUOTA_ERROR:
            return body.get("preview") or None
        time.sleep(2 ** attempt)
    return None


def _is_mp3(header):
    return header.startswith(b"ID3") or (len(header) >= 2 and
                                          header[0] == 0xff and header[1] & 0xe0 == 0xe0)


def download_previews(tracks, out_dir=PREVIEW_DIR, pause=MIN_INTERVAL, retries=0, backoff=5.0, errors=None,
                      timeout=30):
    """Fetch any missing previews into out_dir/<track_id>.mp3.

    Resumable: cached clips with MP3 headers are kept; invalid files are retried.
    Failed audio fetches are retried `retries` times with exponential backoff
    (CDN throttling is transient); a missing preview URL is not retried.
    Returns ({track_id: path}, [ids unavailable or whose download failed]);
    `errors`, if given, receives {track_id: reason} for each failure. `timeout` (s) bounds each audio request:
    a stalled CDN request otherwise holds a whole pipeline chunk.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    have, unavailable = {}, []
    errors = {} if errors is None else errors
    for tid, meta in tracks.items():
        dest = out_dir / f"{tid}.mp3"
        if dest.exists():
            with dest.open("rb") as cached:
                valid = _is_mp3(cached.read(3))
            if valid:
                have[tid] = dest
                continue
        part = dest.with_suffix(".mp3.part")
        try:
            try:
                url = meta.get("preview_url") or preview_url(meta["isrc"], session)
            except requests.RequestException as exc:
                url, errors[tid] = None, type(exc).__name__
            if not url:
                errors.setdefault(tid, "no preview")
                unavailable.append(tid)
                continue
            content = None
            for attempt in range(retries + 1):
                if attempt:
                    time.sleep(backoff * 2 ** (attempt - 1))
                try:
                    response = session.get(url, timeout=timeout)
                except requests.RequestException as exc:
                    errors[tid] = type(exc).__name__
                    continue
                if response.status_code != 200:
                    errors[tid] = f"http {response.status_code}"
                elif not _is_mp3(response.content[:3]):
                    errors[tid] = "not mp3"
                else:
                    content = response.content
                    errors.pop(tid, None)
                    break
            if content is None:
                unavailable.append(tid)
                continue
            part.write_bytes(content)
            part.replace(dest)
            have[tid] = dest
        finally:
            part.unlink(missing_ok=True)
            time.sleep(pause)
    return have, unavailable
