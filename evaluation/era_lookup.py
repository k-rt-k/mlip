"""Release-era labels per recording key, from `eras/eras.parquet` (spotify/scripts/label_eras.py)."""
import json
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from autoresearch.paths import data_path
from evaluation.catalog_store import load_catalog
from evaluation.recordings import recording_key
from evaluation.ytm_test import DATASET, LOOKUP, REFERENCES, song_key
from evaluation_app.retrieval_service import readonly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spotify" / "src"))  # eras imports `deezer` top-level
from eras import era_of  # noqa: E402


def _tracks(dataset, references):
    """video_id -> track dict for every song the YTM adapter keys (seeds, held-out, reference pools)."""
    out = {}
    for e in json.loads(Path(dataset).read_text())["examples"]:
        for t in e["seed_tracks"] + e["held_out_tracks"]:
            out.setdefault(t["video_id"], t)
    for p in json.loads(Path(references).read_text())["prompts"]:
        for s in p["song_support"].values():
            out.setdefault(s["track"]["video_id"], s["track"])
    return out


def _eval_keys(vids, store, data, dataset, references, deezer_map, lookup):
    """video_id -> recording key via `ytm_test.song_key` (plain deezer/yt key when no track metadata)."""
    deezer = json.loads(Path(deezer_map or data_path("ytm-eval", "deezer_map.json")).read_text())
    tracks = _tracks(dataset, references)
    with closing(readonly(lookup or data_path(*LOOKUP))) as db:
        out = {}
        for v in vids:
            if v in tracks:
                out[v] = song_key(tracks[v], deezer, db, store)
            else:
                d = deezer.get(v)
                out[v] = (d and d.get("status") == "matched" and recording_key(d, "")) or "yt:" + v
    return out


def load_eras(data=None, *, store=None, dataset=DATASET, references=REFERENCES, deezer_map=None, lookup=None):
    """DataFrame indexed by recording key: isrc_year, deezer_year, year, era_isrc, era_deezer, era.

    Catalog rows map catalog_id -> `store.keys` (store defaults to the full catalog), eval rows map
    video_id -> the key `evaluation.ytm_test` uses. When several rows share a key (duplicate catalog
    recordings, eval songs matching a catalog key) the EARLIEST year of each column is kept: a
    recording's release era is its first release.
    """
    root = data_path() if data is None else data
    store = load_catalog("full", data=root) if store is None else store
    df = pd.read_parquet(Path(root) / "eras" / "eras.parquet")
    is_cat = df.source == "catalog"
    keys = pd.Series(index=df.index, dtype=object)
    keys[is_cat] = [store.keys[store.row_of[i]] for i in df.catalog_id[is_cat]]
    vids = df.video_id[~is_cat]
    ek = _eval_keys(sorted(set(vids)), store, root, dataset, references, deezer_map, lookup)
    keys[~is_cat] = [ek[v] for v in vids]
    out = pd.DataFrame({"key": keys, "isrc_year": df.isrc_year.astype("Int64"),
                        "deezer_year": pd.to_numeric(df.deezer_date.str[:4], errors="coerce").astype("Int64"),
                        "year": df.year.astype("Int64")})
    out = out.groupby("key").min()          # min skips <NA>: earliest known year
    for col, src in (("era_isrc", "isrc_year"), ("era_deezer", "deezer_year"), ("era", "year")):
        out[col] = pd.Series([era_of(None if pd.isna(y) else int(y)) for y in out[src]], index=out.index, dtype=object)
    return out


def era_of_rows(store, eras) -> list:
    """Era label (or None) per catalog row, by recording key."""
    era = eras["era"].to_dict()
    return [era.get(k) for k in store.keys]
