"""era_lookup on tiny fake files (parquet, deezer map, lookup db, dataset, references)."""
import json
import re
import sqlite3

import numpy as np
import pandas as pd

from evaluation.catalog_store import CatalogStore
from evaluation.era_lookup import era_of_rows, load_eras
from evaluation_app.retrieval_service import build_lookup

ROWS = [("a1", "Alpha", "Ann", 100, "USAAA0000001"), ("b2", "Beta", "Bob", 200, None),
        ("c3", "Gamma", "Cy", 300, "USAAA0000003"), ("a9", "AlphaDup", "Ann", 100, "USAAA0000001")]


def trk(vid, title, artist, dur=100):
    return {"video_id": vid, "title": title, "artists": [artist], "duration_seconds": dur}


def test_load_eras_and_rows(tmp_path):
    ids = [r[0] for r in ROWS]
    keys = [f"isrc:{r[4]}" if r[4] else f"mpd:{r[0]}" for r in ROWS]
    store = CatalogStore(ids, np.eye(4, 8, dtype="float32"), keys, np.zeros(4, "int64"),
                         [r[2] for r in ROWS], {i: n for n, i in enumerate(ids)})
    src = tmp_path / "s.sqlite"
    con = sqlite3.connect(src)
    con.execute("CREATE TABLE tracks (id TEXT, title TEXT, artist TEXT, duration INTEGER, isrc TEXT)")
    con.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)", ROWS)
    con.commit(); con.close()
    build_lookup(src, tmp_path / "lookup.sqlite")
    (tmp_path / "deezer.json").write_text(json.dumps({"v1": {"status": "matched", "isrc": "USAAA0000003"}}))
    (tmp_path / "ds.json").write_text(json.dumps({"examples": [
        {"seed_tracks": [trk("v1", "x", "y")], "held_out_tracks": [trk("v2", "Beta", "Bob", 200)]}]}))
    (tmp_path / "ref.json").write_text(json.dumps({"prompts": [
        {"song_support": {"s": {"track": trk("v3", "Nope", "Nobody")}}}]}))
    (tmp_path / "eras").mkdir()
    pd.DataFrame([
        ("catalog:a1", "catalog", "a1", None, 2012, None, 2012, "2010-13"),
        ("catalog:a9", "catalog", "a9", None, 2008, "2008-05-01", 2008, "<=2009"),   # same key as a1
        ("catalog:c3", "catalog", "c3", None, 2005, None, 2005, "<=2009"),           # same key as the row below
        ("catalog:b2", "catalog", "b2", None, None, None, None, None),
        ("catalog:c3x", "catalog", "c3", None, 2005, "2019-01-01", 2019, "2018-20"),
        ("eval:v1", "eval", None, "v1", 2015, "2016-03-03", 2016, "2014-17"),        # keys to c3's isrc
        ("eval:v2", "eval", None, "v2", None, "2022-01-01", 2022, "2021+"),          # title-matches b2
        ("eval:v3", "eval", None, "v3", 1999, None, 1999, "<=2009"),                 # no match: yt:v3
    ], columns=["key", "source", "catalog_id", "video_id", "isrc_year", "deezer_date", "year", "era"]
    ).to_parquet(tmp_path / "eras" / "eras.parquet", index=False)

    touches = tmp_path / "autoresearch" / "test_touches.jsonl"
    cat = load_eras(tmp_path, store=store)                 # default: catalog rows only, no touch, no eval files read
    assert not touches.exists()
    assert set(cat.index) == {"isrc:USAAA0000001", "mpd:b2", "isrc:USAAA0000003"}
    assert cat.loc["isrc:USAAA0000003"].deezer_year == 2019 and pd.isna(cat.loc["mpd:b2"].year)
    eras = load_eras(tmp_path, store=store, include_eval=True, dataset=tmp_path / "ds.json",
                     references=tmp_path / "ref.json", deezer_map=tmp_path / "deezer.json",
                     lookup=tmp_path / "lookup.sqlite")
    t = [json.loads(line) for line in touches.read_text().splitlines()]
    assert len(t) == 1 and t[0]["event"] == "test_touch" and t[0]["name"] == "era_lookup" and t[0]["split"] == "ytm-test"
    assert re.fullmatch(r"era_lookup-\d{8}T\d{12}", t[0]["run_id"])
    from experiments.autoresearch.leaderboard_md import render
    assert "Test touches logged: 1" in render([], t)
    load_eras(tmp_path, store=store, include_eval=True, touch_logged=True, dataset=tmp_path / "ds.json",
              references=tmp_path / "ref.json", deezer_map=tmp_path / "deezer.json", lookup=tmp_path / "lookup.sqlite")
    assert len(touches.read_text().splitlines()) == 1     # caller already logged its touch: no second one
    assert list(eras.columns) == ["isrc_year", "deezer_year", "year", "era_isrc", "era_deezer", "era"]
    a = eras.loc["isrc:USAAA0000001"]                      # duplicate key: earliest of each column
    assert (a.isrc_year, a.year, a.era, a.era_isrc, a.deezer_year, a.era_deezer) == (2008, 2008, "<=2009", "<=2009", 2008, "<=2009")
    c = eras.loc["isrc:USAAA0000003"]                      # catalog + eval row merge
    assert (c.isrc_year, c.deezer_year, c.year, c.era_deezer, c.era) == (2005, 2016, 2016, "2014-17", "2014-17")  # year = deezer if known (not min of year)
    b = eras.loc["mpd:b2"]
    assert b.year == 2022 and b.era == "2021+" and pd.isna(b.isrc_year) and b.era_isrc is None
    assert eras.loc["yt:v3"].era == "<=2009"
    assert era_of_rows(store, eras) == ["<=2009", "2021+", "2014-17", "<=2009"]
    assert era_of_rows(store.subset([0]), eras.drop("isrc:USAAA0000001")) == [None]


def test_load_eras_adds_post2017_rows(tmp_path):
    store = CatalogStore(["a1"], np.eye(1, 8, dtype="float32"), ["isrc:USAAA0000001"], np.zeros(1, "int64"),
                         ["Ann"], {"a1": 0})
    (tmp_path / "eras").mkdir()
    (tmp_path / "post2017").mkdir()
    pd.DataFrame([("catalog:a1", "catalog", "a1", None, 2012, None, 2012, "2010-13")],
                 columns=["key", "source", "catalog_id", "video_id", "isrc_year", "deezer_date", "year", "era"]
                 ).to_parquet(tmp_path / "eras" / "eras.parquet", index=False)
    pd.DataFrame({"key": ["isrc:USNEW1900001"], "catalog_id": ["p17:x"], "isrc_year": [2019],
                  "deezer_date": ["2019-06-01"]}).to_parquet(tmp_path / "post2017" / "eras.parquet")
    assert set(load_eras(tmp_path, store=store).index) == {"isrc:USAAA0000001"}
    e = load_eras(tmp_path, store=store, include_post2017=True)
    r = e.loc["isrc:USNEW1900001"]
    assert (r.isrc_year, r.deezer_year, r.era_isrc, r.era) == (2019, 2019, "2018-20", "2018-20")
