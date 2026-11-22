"""Stream Million Playlist Dataset playlists; training code uses `iter_train_playlists` only.

`iter_playlists` also yields mpd-dev/mpd-test playlists, so using it for training (or for popularity
counts) leaks held-out answers. `iter_train_playlists` drops every pid in the verified exclude list.
"""
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash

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


def load_exclude_pids(splits_dir=None) -> frozenset[int]:
    """mpd-dev + mpd-test pids from exclude_pids.json, verified against SPLITS.json's recorded hash."""
    d = Path(splits_dir) if splits_dir is not None else data_path("splits", "v1")
    path, manifest = d / "exclude_pids.json", d / "SPLITS.json"
    for p in (path, manifest):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: cannot separate training playlists from dev/test")
    want = json.loads(manifest.read_text()).get("files", {}).get("exclude_pids.json")
    got = file_hash(path)
    if got != want:
        raise ValueError(f"exclude_pids.json hash {got} != SPLITS.json record {want}; refusing to train")
    return frozenset(json.loads(path.read_text()))


def iter_train_playlists(archive=None, *, splits_dir=None) -> Iterator[Playlist]:
    """Playlists outside mpd-dev/mpd-test. Validates eagerly (raises at call, not first next())."""
    exclude = load_exclude_pids(splits_dir)
    archive = Path(archive) if archive is not None else data_path("mpd", "archive.zip")
    return (p for p in iter_playlists(archive) if p.pid not in exclude)


def count_occurrences(playlists: Iterable[Playlist], ids: list[str]) -> np.ndarray:
    """int64 playlist-entry counts aligned to `ids`; every entry counts, duplicates included
    (the semantics of `spotify.src.mpd.build_catalog`'s `occurrences`)."""
    counts = Counter()
    for p in playlists:
        counts.update(p.track_ids)
    return np.array([counts.get(i, 0) for i in ids], dtype=np.int64)
