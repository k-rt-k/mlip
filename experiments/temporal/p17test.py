"""Q7 post-2017 test set with ground truth: does CLAP rank post-2017 songs worse than older songs?

Examples: public YouTube Music playlists whose embedded songs are mostly ISRC 2018+ (`p17test.yaml`, frozen before
collection; built by `p17test_data.py`); 5 seeds, the rest hidden, prompt = playlist title. Catalog
"full+post2017+p17test": every hidden song is reachable. Methods (harness `evaluate`, masked inputs, top-50 keys):
seed_centroid / clap_text (plain CLAP, the deployed arm's components) and clap_plus seeds / text (committed configs).
Per hidden song: hit@50, ISRC era (from its key) and Deezer era (release date fetched by post2017_collect), and
whether it is an MPD catalog row. The clean contrast holds pipeline and popularity fixed: among hidden songs NOT
in MPD (Deezer preview + pinned CLAP like every test-set row, 0 MPD occurrences), post-2017 minus pre-2018 hit@50,
with a playlist-bootstrap CI. Seeds of these playlists are mostly post-2017 too, so the contrast is also reported by
seed era (modal ISRC era of the 5 seeds, post-2017 vs pre-2018): era matching between seeds and answers favours
whichever era the seeds come from.
"""
import collections
import json

import numpy as np
import pandas as pd

from autoresearch.gpu_lock import gpu_slot
from evaluation.examples import Example, load_examples
from evaluation.run import evaluate, opaque_key, resolve_method
from experiments.temporal.common import (IN_WINDOW, POST_2017, SOURCES, bar_figure, boot_diff, boot_stat, by_era, fmt,
                                         harness_spec, md_table, temporal_dir, write_json, write_md)
from experiments.temporal.p17test_data import root
from spotify.src.eras import era_of, isrc_year

KIND = "full+post2017+p17test"
METHODS = {"seed_centroid": ("experiments.autoresearch.methods.baselines:seed_centroid", "seeds", {}),
           "clap_text": ("experiments.autoresearch.methods.baselines:clap_text", "prompt", {})}


def method_specs() -> dict:
    return {**METHODS, "clap_plus_seeds": harness_spec("clap_plus_seeds"), "clap_plus_text": harness_spec("clap_plus_text")}


def with_seed_rows(examples, store) -> list[Example]:
    """Fill seed_ids with the first catalog row of each seed key (RunContext reads seed vectors from them)."""
    first = {}
    for i, k in zip(store.ids, store.keys):
        first.setdefault(k, i)
    return [Example(e.example_id, e.split, e.prompt, tuple(first[k] for k in e.seed_keys if k in first),
                    e.seed_keys, e.hidden_keys, e.meta) for e in examples]


def era_labels(keys, dates_file) -> dict[str, dict[str, str]]:
    """{key: {"era_isrc", "era_deezer"}}; ISRC year from the key, Deezer year from the collected release date."""
    dz = pd.read_parquet(dates_file, columns=["key", "deezer_date"]).drop_duplicates("key").set_index("key")["deezer_date"]
    out = {}
    for k in keys:
        dy = dz.get(k)
        dyear = int(str(dy)[:4]) if isinstance(dy, str) and dy[:4].isdigit() else None
        out[k] = {"era_isrc": era_of(isrc_year(k.removeprefix("isrc:"))) or "unknown", "era_deezer": era_of(dyear) or "unknown"}
    return out


def predictions(sh, name, spec, mode, extra, examples, store) -> dict:
    """{example_id: top-50 keys}, cached on disk by examples file, method and catalog size."""
    from autoresearch.provenance import file_hash
    path = root() / "examples.jsonl"
    cache = temporal_dir("p17test", f"{name}-{file_hash(path)[:12]}-{len(store.ids)}.json")
    if cache.exists():
        return json.loads(cache.read_text())
    cfg = {"name": f"temporal-p17test-{name}", "mode": mode, "catalog": KIND, "seed": 0, "k_out": 50, **extra}
    with gpu_slot("infer", label=cfg["name"]):
        _, preds = evaluate(resolve_method(spec), examples, store, cfg, [0], key=opaque_key(path))
    cache.write_text(json.dumps(preds, sort_keys=True))
    return preds


def side(era: str) -> str | None:
    return "post-2017" if era in POST_2017 else "pre-2018" if era in IN_WINDOW else None


def seed_era(seed_keys, eras) -> str | None:
    """Modal side (post-2017 / pre-2018) of the seeds' ISRC eras; ties -> None. `eras` must cover the seed keys."""
    c = collections.Counter(side(eras[k]["era_isrc"]) for k in seed_keys)
    c.pop(None, None)
    top = c.most_common()
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None


def records(examples, preds, eras, mpd_keys) -> list[dict]:
    out = []
    for e in examples:
        if e.example_id not in preds:
            continue
        top, se = set(preds[e.example_id]), seed_era(e.seed_keys, eras)
        for k in sorted(e.hidden_keys - set(e.seed_keys)):
            out.append({"group": e.meta["source_example_id"], "key": k, "hit50": float(k in top),
                        "in_mpd": k in mpd_keys, "seed_era": se, **eras[k]})
    return out


def _contrast(recs, s):
    col = SOURCES[s]
    new = [r[col] in POST_2017 for r in recs]
    old = [r[col] in IN_WINDOW for r in recs]
    return boot_diff([r["hit50"] for r in recs], [r["group"] for r in recs], new, old)


def analyse(recs) -> dict:
    nm = [r for r in recs if not r["in_mpd"]]
    out = {"overall": boot_stat([r["hit50"] for r in recs], [r["group"] for r in recs], binary=True),
           "n_in_mpd": sum(r["in_mpd"] for r in recs), "n_not_in_mpd": len(nm)}
    cells = {}
    for se in ("post-2017", "pre-2018"):
        for he in ("post-2017", "pre-2018"):
            sub = [r for r in nm if r["seed_era"] == se and side(r["era_isrc"]) == he]
            if sub:
                cells[f"seeds {se} / song {he}"] = boot_stat([r["hit50"] for r in sub], [r["group"] for r in sub], binary=True)
    out["by_seed_era_not_in_mpd"] = cells
    for s in SOURCES:
        out[s] = {"hit50": by_era(recs, "hit50", s, binary=True), "hit50_not_in_mpd": by_era(nm, "hit50", s, binary=True),
                  "post_minus_pre_not_in_mpd": _contrast(nm, s), "post_minus_pre_all": _contrast(recs, s)}
    return out


def run(sh) -> dict:
    d = root()
    store = sh.store(KIND)
    examples = with_seed_rows(load_examples(d / "examples.jsonl"), store)
    hidden = {k for e in examples for k in e.hidden_keys}
    eras = era_labels(hidden | {k for e in examples for k in e.seed_keys}, d / "eras.parquet")   # seeds: seed_era
    mpd_keys = set(sh.store("full").keys)
    res = {"selection": json.loads((d / "selection.json").read_text()), "playlists": len(examples),
           "hidden_songs": len(hidden), "methods": {}}
    for name, (spec, mode, extra) in method_specs().items():
        ex = [e for e in examples if mode != "prompt" or e.prompt]
        preds = predictions(sh, name, spec, mode, extra, ex, store)
        res["methods"][name] = {"mode": mode, **analyse(records(ex, preds, eras, mpd_keys))}
    res["answer"] = _answer(res)
    res["figures"] = _figures(res)
    write_json("p17test", res)
    write_md("p17test", _markdown(res))
    return res


def _answer(res) -> str:
    M = res["methods"]
    c = lambda m, s: M[m][s]["post_minus_pre_not_in_mpd"]
    dtxt = lambda x: "-" if x["diff"] is None else f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    rate = lambda m, s, f: ", ".join(f"{e} {fmt(v, 3)}" for e, v in M[m][s][f].items() if e != "unknown")
    return (f"{res['playlists']} YouTube Music playlists (mostly ISRC 2018+ songs; {res['hidden_songs']:,} distinct "
            f"hidden songs, all reachable). Among hidden songs not in MPD (same Deezer/CLAP pipeline, no MPD popularity), "
            f"post-2017 minus pre-2018 hit@50, ISRC / Deezer era: "
            + "; ".join(f"{m} {dtxt(c(m, 'isrc'))} / {dtxt(c(m, 'deezer'))}" for m in M)
            + f". seed_centroid hit@50 not in MPD by ISRC era: {rate('seed_centroid', 'isrc', 'hit50_not_in_mpd')}; "
            "by seed era x song era (ISRC): " + ", ".join(f"{k} {fmt(v, 3)}" for k, v in M["seed_centroid"]["by_seed_era_not_in_mpd"].items())
            + ". "
            "clap_plus by ISRC era, all hidden songs: "
            + "; ".join(f"{m} {rate(m, 'isrc', 'hit50')}" for m in ("clap_plus_seeds", "clap_plus_text") if m in M) + ".")


def _figures(res) -> dict:
    M = res["methods"]
    figs = {}
    for s in SOURCES:
        f = f"p17test_{s}"
        bar_figure(f, {m: M[m][s]["hit50_not_in_mpd"] for m in ("seed_centroid", "clap_text")}
                   | {f"{m} (all songs)": M[m][s]["hit50"] for m in ("clap_plus_seeds", "clap_plus_text")},
                   f"post-2017 test set: hit@50 of hidden songs by {s} era", "hit@50")
        figs[f] = (f"Q7 post-2017 YouTube Music test set: song-level hit@50 by {s} era for plain CLAP (hidden songs "
                   "not in MPD, which share one embedding pipeline and have no MPD popularity) and clap_plus (all "
                   "hidden songs); 95% playlist-bootstrap or exact CIs.")
    return figs


def _markdown(res) -> str:
    M = res["methods"]
    dtxt = lambda x: "-" if x["diff"] is None else f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] (n {x['n_a']} vs {x['n_b']})"
    md = ["# Q7 post-2017 test set with ground truth", "",
          f"Selection (frozen in `experiments/temporal/p17test.yaml`): {json.dumps(res['selection'])}. Catalog `{KIND}`.",
          "hit@50 = hidden song in the top 50 (seed songs dropped); 95% playlist-bootstrap CIs, `*` = exact.", ""]
    for m, a in M.items():
        md += [f"## {m} ({a['mode']} mode), overall hit@50 {fmt(a['overall'], 4)}; hidden songs in MPD {a['n_in_mpd']}, "
               f"not in MPD {a['n_not_in_mpd']}", ""]
        for s in SOURCES:
            eras = [e for e in [*IN_WINDOW, *POST_2017, "unknown"] if e in a[s]["hit50"]]
            md += [f"### {s} era", "", md_table(["era", "hit@50 all", "hit@50 not in MPD"],
                   [[e, fmt(a[s]["hit50"].get(e), 4), fmt(a[s]["hit50_not_in_mpd"].get(e), 4)] for e in eras]), "",
                   f"post-2017 minus pre-2018, not in MPD: {dtxt(a[s]['post_minus_pre_not_in_mpd'])}; all hidden songs: "
                   f"{dtxt(a[s]['post_minus_pre_all'])}", ""]
        md += ["Not in MPD, by seed era x song era (ISRC):", "",
               md_table(["cell", "hit@50"], [[k, fmt(v, 4)] for k, v in a["by_seed_era_not_in_mpd"].items()]), ""]
    return "\n".join(md)
