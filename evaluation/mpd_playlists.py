"""Stream Million Playlist Dataset playlists and load track popularity."""
import json
import re
import sqlite3
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

_SLICE = re.compile(r"mpd\.slice\.\d+-\d+\.json$")
_URI_PREFIX = "spotify:track:"


@dataclass(frozen=True)
class Playlist:
    pid: int
    name: str
    track_ids: tuple[str, ...]  # playlist order, duplicates kept
    modified_at: int


def iter_playlists(archive: Path, *, slices: Iterable[str] | None = None) -> Iterator[Playlist]:
    """Yield playlists one slice at a time in sorted slice order; `slices` restricts by zip name."""
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if _SLICE.search(n))
        if slices is not None:
            wanted = set(slices)
            names = [n for n in names if n in wanted]
        for name in names:
            with z.open(name) as f:
                playlists = json.load(f)["playlists"]
            for p in playlists:
                yield Playlist(
                    pid=p["pid"],
                    name=p["name"],
                    track_ids=tuple(t["track_uri"].removeprefix(_URI_PREFIX) for t in p["tracks"]),
                    modified_at=p["modified_at"],
                )


def occurrences(catalog_sqlite: Path) -> dict[str, int]:
    """Track id -> playlist occurrence count (popularity) from the MPD catalog."""
    con = sqlite3.connect(f"file:{catalog_sqlite}?mode=ro", uri=True)
    try:
        return dict(con.execute("SELECT id, occurrences FROM tracks"))
    finally:
        con.close()
