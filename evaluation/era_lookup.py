"""Release-era labels per recording key, from `eras/eras.parquet` (spotify/scripts/label_eras.py)."""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from autoresearch import leaderboard
from autoresearch.paths import data_path
from evaluation.catalog_store import load_catalog
from evaluation.pool_keys import video_keys
from spotify.src.eras import era_of


def load_eras(data=None, *, store=None, include_eval=False, touch_logged=False, include_post2017=False,
              **key_inputs):
    """DataFrame indexed by recording key: isrc_year, deezer_year, year, era_isrc, era_deezer, era.

    Catalog rows map catalog_id -> `store.keys` (store defaults to the full catalog; for eval rows it must
    be the FULL catalog, as in `ytm_test`). `include_eval=False` (default) labels catalog rows only and
    never touches ytm-test. `include_eval=True` first logs a ytm-test touch (the eval keys need the YTM
    track metadata, incl. held-out songs; skipped when the caller passes `touch_logged=True` because it
    already logged one), then maps eval video_id -> the `ytm_test.song_key` key;
    `key_inputs` (dataset, references, deezer_map, lookup) override the default paths.
    `include_post2017=True` adds the post-2017 extension's rows (`post2017/eras.parquet`, already keyed by
    ISRC; spotify/scripts/post2017_collect.py).
    When several rows share a key the EARLIEST year of each column is kept (a recording's first
    release); `year` is then recomputed as deezer_year if known else isrc_year (label_eras rule).
    """
    root = Path(data_path() if data is None else data)
    df = pd.read_parquet(root / "eras" / "eras.parquet")
    if not include_eval:
        df = df[df.source == "catalog"]
    elif not touch_logged:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        leaderboard.log_test_touch({"run_id": f"era_lookup-{stamp}", "name": "era_lookup", "split": "ytm-test",
                                    "purpose": "era labels for eval songs (key metadata)"},
                                   root / "autoresearch" / "test_touches.jsonl")
    store = load_catalog("full", data=root) if store is None else store
    is_cat = df.source == "catalog"
    keys = pd.Series(index=df.index, dtype=object)
    keys[is_cat] = [store.keys[store.row_of[i]] for i in df.catalog_id[is_cat]]
    if include_eval:
        vids = df.video_id[~is_cat]
        ek = video_keys(sorted(set(vids)), store, root, **key_inputs)
        keys[~is_cat] = [ek[v] for v in vids]
    frames = [pd.DataFrame({"key": keys, "isrc_year": df.isrc_year, "deezer_date": df.deezer_date})]
    if include_post2017:
        frames.append(pd.read_parquet(root / "post2017" / "eras.parquet", columns=["key", "isrc_year", "deezer_date"]))
    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"key": df.key, "isrc_year": df.isrc_year.astype("Int64"),
                        "deezer_year": pd.to_numeric(df.deezer_date.str[:4], errors="coerce").astype("Int64")})
    out = out.groupby("key").min()          # min skips <NA>: earliest known year
    out["year"] = out.deezer_year.fillna(out.isrc_year)
    for col, src in (("era_isrc", "isrc_year"), ("era_deezer", "deezer_year"), ("era", "year")):
        out[col] = pd.Series([era_of(None if pd.isna(y) else int(y)) for y in out[src]], index=out.index, dtype=object)
    return out[["isrc_year", "deezer_year", "year", "era_isrc", "era_deezer", "era"]]


def era_of_rows(store, eras) -> list:
    """Era label (or None) per catalog row, by recording key."""
    era = eras["era"].to_dict()
    return [era.get(k) for k in store.keys]
