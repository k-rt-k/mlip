"""Q2b distractors: does the Q2 recovery survive real post-2017 songs that are not answers?

`full+pool` adds only YTM eval songs (an answer-enriched catalog). `full+pool+post2017` also adds ~100k songs
released 2018+ from LAION-DISCO-12M (Deezer previews, same CLAP; spotify/scripts/post2017_candidates.py,
post2017_collect.py), none of them ytm-test answers. Each method is re-scored by the harness on that catalog
(logged test touch, leaderboard row) and compared, per hidden song, with the saved `full+pool` runs of
`intervention`:
  catalog composition by era (full vs full+post2017, catalog rows only),
  hit@50 among reachable songs with and without distractors, per era, and the post-2017 minus <=2009
  difference with distractors (joint group bootstrap),
  displaced share = reachable hits under full+pool that drop out of the top 50 once the distractors are added,
  intrusion = share of top-50 slots taken by distractor rows, for examples with and without a post-2017 answer,
  organic coverage = share of ytm-test hidden songs present in full+post2017 (no pool), per era: how much of the
  catalog gap a generic post-2017 corpus closes without adding the answers themselves.
Reproduction without new test touches: `run_all --reuse-runs` (run ids in $MLIP_DATA/temporal/distractor_runs.json).
"""
import collections
import json

import numpy as np

from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import load_config
from evaluation.era_lookup import load_eras
from evaluation.run import run_config
from evaluation.scoring import group_of
from experiments.temporal import intervention
from experiments.temporal.common import (ERA_ORDER, METHODS, POST_2017, REPO, SOURCES, bar_figure, boot_diff, boot_stat,
                                         by_era, era_table, fmt, grouped_bars, hidden_records, load_split, md_table, temporal_dir,
                                         write_json, write_md)

KIND = "full+pool+post2017"
CONFIGS = REPO / "experiments" / "autoresearch" / "configs"
RUNS = "distractor_runs.json"


def config_path(method):
    return CONFIGS / f"temporal-{method}-{METHODS[method]}-ytm-test-fullpoolp17.yaml"


def score_runs(allow_dirty=False) -> dict:
    out, log = {}, {}
    for m in METHODS:
        cfg = load_config(config_path(m))
        with gpu_slot("infer", label=cfg["name"]):
            run = run_config(cfg, allow_dirty=allow_dirty, test=True, repo=REPO)
        out[m], log[cfg["name"]] = run.path, run.run_id
    temporal_dir(RUNS).write_text(json.dumps(log, indent=1, sort_keys=True))
    return out


def saved_runs() -> dict:
    log = json.loads(temporal_dir(RUNS).read_text())
    return {m: data_path("autoresearch", "runs") / log[load_config(config_path(m))["name"]] for m in METHODS}


def composition(full_keys, extra_keys, eras) -> dict:
    """{era column: {era: {"full": n, "post2017": n}}} over catalog rows (keys) of full and of the extension."""
    out = {}
    for s in SOURCES:
        lab = {k: v for k, v in eras[f"era_{s}"].items() if isinstance(v, str)}
        count = lambda keys: collections.Counter(lab.get(k, "unknown") for k in keys)
        f, x = count(full_keys), count(extra_keys)
        out[s] = {e: {"full": f[e], "post2017": x[e]} for e in ERA_ORDER}
    return out


def song_outcomes(examples, preds_pool, preds_p17, maps, pool_keys) -> list[dict]:
    """Hidden-song records: reachable (in full+pool), hit_pool, hit_p17, displaced (defined on reachable hits)."""
    recs = hidden_records(examples, maps)
    for r in recs:
        r["reachable"] = r["key"] in pool_keys
        r["hit_pool"] = float(r["key"] in set(preds_pool[r["example_id"]]))
        r["hit_p17"] = float(r["key"] in set(preds_p17[r["example_id"]]))
        r["reach_hit_pool"] = r["hit_pool"] if r["reachable"] else None
        r["reach_hit_p17"] = r["hit_p17"] if r["reachable"] else None
        r["displaced"] = 1.0 - r["hit_p17"] if r["hit_pool"] else None
    return recs


def intrusion(examples, preds, extra_keys, maps) -> dict:
    """Mean share of top-50 keys that are distractor rows, for examples with / without a post-2017 answer."""
    out = {}
    for label, want in (("with_post2017_answer", True), ("without", False)):
        vals, groups = [], []
        for r in examples:
            has = any(maps["isrc"].get(k) in POST_2017 or maps["deezer"].get(k) in POST_2017
                      for k in set(r.hidden_keys) - set(r.seed_keys))
            top = preds.get(r.example_id, [])
            if has == want and top:
                vals.append(sum(k in extra_keys for k in top) / len(top))
                groups.append(group_of(r))
        out[label] = boot_stat(vals, groups) if vals else None
    return out


def _stats(recs, s) -> dict:
    col = SOURCES[s]
    reach = [r for r in recs if r["reachable"]]
    diff = lambda f: boot_diff([r[f] for r in reach], [r["group"] for r in reach],
                               [r[col] in POST_2017 for r in reach], [r[col] == "<=2009" for r in reach])
    return {"hit_among_reachable_pool": by_era(recs, "reach_hit_pool", s, binary=True),
            "hit_among_reachable_p17": by_era(recs, "reach_hit_p17", s, binary=True),
            "displaced": by_era(recs, "displaced", s, binary=True),
            "post2017_minus_le2009": {"pool": diff("hit_pool"), "pool+post2017": diff("hit_p17")}}


def run(sh, allow_dirty=False, reuse=False) -> dict:
    p17_runs = saved_runs() if reuse else score_runs(allow_dirty)
    pool_runs = intervention.saved_runs()
    pool_keys, all_keys = set(sh.store("full+pool").keys), sh.store(KIND).keys
    extra_keys = set(all_keys) - pool_keys
    full_keys = sh.store("full").keys
    eras = load_eras(include_post2017=True)
    res = {"run_ids": json.loads(temporal_dir(RUNS).read_text()), "distractors": len(extra_keys),
           "composition": composition(full_keys, extra_keys, eras)}
    organic = hidden_records(load_split("ytm-test", "seeds"), sh.maps, sh.store("full+post2017").keys)
    for r in organic:
        r["present"] = float(r["in_catalog"])
    res["organic_coverage"] = {s: by_era(organic, "present", s, binary=True) for s in SOURCES}
    for m in METHODS:
        pp = json.loads((pool_runs[m]["full+pool"] / "predictions.json").read_text())
        p17 = json.loads((p17_runs[m] / "predictions.json").read_text())
        examples = load_split("ytm-test", METHODS[m])
        recs = song_outcomes(examples, pp, p17, sh.maps, pool_keys)
        both = lambda f: boot_stat([r[f] for r in recs if r[f] is not None],
                                   [r["group"] for r in recs if r[f] is not None], binary=True)
        res[m] = {"overall": {f: both(f) for f in ("reach_hit_pool", "reach_hit_p17", "displaced")},
                  "intrusion": intrusion(examples, p17, extra_keys, sh.maps),
                  **{s: _stats(recs, s) for s in SOURCES}}
    res["answer"] = _answer(res)
    res["figures"] = _figures(res)
    write_json("distractors", res)
    write_md("distractors", _markdown(res))
    return res


def _answer(res) -> str:
    sc = res["seed_centroid"]
    o, i = sc["overall"], sc["intrusion"]
    d = sc["isrc"]["post2017_minus_le2009"]
    n17 = sum(v["post2017"] for e, v in res["composition"]["isrc"].items() if e in POST_2017)
    return (f"With {res['distractors']:,} non-answer songs added ({n17:,} ISRC-dated 2018+), seed_centroid's hit@50 among "
            f"reachable hidden songs goes from {fmt(o['reach_hit_pool'])} to {fmt(o['reach_hit_p17'])}; "
            f"{fmt(o['displaced'])} of full+pool hits are displaced. Distractors take {fmt(i['with_post2017_answer'])} "
            f"of top-50 slots for examples with a post-2017 answer vs {fmt(i['without'])} without. Post-2017 minus "
            f"<=2009 among reachable (ISRC): {fmt(d['pool'])} without distractors, {fmt(d['pool+post2017'])} with them.")


def _figures(res) -> dict:
    c = res["composition"]["isrc"]
    eras = [e for e in ERA_ORDER if e != "unknown"]
    grouped_bars("distractors_composition", {"MPD catalog (full)": {e: {"mean": c[e]["full"]} for e in eras},
                                             "post-2017 extension": {e: {"mean": c[e]["post2017"]} for e in eras}},
                 eras, "Catalog songs by ISRC era, before and after the post-2017 extension", "catalog songs",
                 counts=True)
    figs = {"distractors_composition": f"Catalog rows by ISRC era: the MPD catalog and the {res['distractors']:,} "
                                       "post-2017 LAION-DISCO songs added as non-answer distractors."}
    for m in METHODS:
        for s in SOURCES:
            f = f"distractors_{m}_{s}"
            bar_figure(f, {"full+pool": res[m][s]["hit_among_reachable_pool"],
                           "full+pool+post2017": res[m][s]["hit_among_reachable_p17"]},
                       f"{m}: hit@50 among reachable hidden songs, with and without post-2017 distractors ({s} era)",
                       "hit@50 (per reachable song)")
            figs[f] = (f"{m} ({METHODS[m]} mode) on ytm-test: hit@50 among reachable hidden songs on full+pool vs with "
                       f"{res['distractors']:,} post-2017 non-answer songs added, by {s} era, 95% group-bootstrap or exact CIs.")
    return figs


def _markdown(res) -> str:
    md = ["# Distractors: real post-2017 non-answer songs added to full+pool (ytm-test)", "",
          f"Distractors: {res['distractors']:,} LAION-DISCO-12M songs with ISRC and Deezer years >= 2018 (strict "
          "Deezer match, preview embedded with the pinned CLAP), none in MPD or among ytm-test songs. Reachable = in "
          "full+pool. n = hidden-song instances; 95% group-bootstrap CIs, `*` = Clopper-Pearson.", "",
          "## Catalog composition (catalog rows by era)", ""]
    for s in SOURCES:
        c = res["composition"][s]
        md += [f"### {s} era", "", md_table(["era", "full (MPD)", "post-2017 extension"],
                                            [[e, c[e]["full"], c[e]["post2017"]] for e in ERA_ORDER]), ""]
    md += ["## Organic coverage: ytm-test hidden songs present in full+post2017 (no pool)", ""]
    for s in SOURCES:
        md += [f"### {s} era", "", era_table({"present": res["organic_coverage"][s]}, ""), ""]
    for m in METHODS:
        r = res[m]
        md += [f"## {m} ({METHODS[m]} mode)", "",
               md_table(["quantity", "value"],
                        [["hit@50 among reachable, full+pool", fmt(r["overall"]["reach_hit_pool"])],
                         ["hit@50 among reachable, full+pool+post2017", fmt(r["overall"]["reach_hit_p17"])],
                         ["displaced share of full+pool hits", fmt(r["overall"]["displaced"])],
                         ["top-50 share taken by distractors (examples with a post-2017 answer)",
                          fmt(r["intrusion"]["with_post2017_answer"])],
                         ["top-50 share taken by distractors (other examples)", fmt(r["intrusion"]["without"])]]), ""]
        for s in SOURCES:
            md += [f"### {s} era", "", era_table({"hit among reachable (full+pool)": r[s]["hit_among_reachable_pool"],
                                                 "hit among reachable (+post2017)": r[s]["hit_among_reachable_p17"],
                                                 "displaced": r[s]["displaced"]}, ""), "",
                   md_table(["post-2017 minus <=2009 (among reachable)", "value"],
                            [[k, fmt(v)] for k, v in r[s]["post2017_minus_le2009"].items()]), ""]
    return "\n".join(md)
