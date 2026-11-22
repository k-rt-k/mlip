"""Q2 intervention: add the 1,741 YTM pool songs missing from MPD to the catalog and re-score ytm-test.

Each method is scored by the harness (`evaluation.run.run_config(..., test=True)`, which logs the test
touch and a leaderboard row) on `full` and on `full+pool`. From each run's predictions.json (top-50 keys,
seed keys dropped), per hidden song: hit under full, hit under full+pool. Per era (both sources), pooled
over hidden-song instances (example x song; songs shared by the 5- and 20-seed copies count twice) with
group-bootstrap (or exact, for 0/n and small cells) CIs:
  song-level hit@50 on full / full+pool, reachable share (song in the scored catalog), hit@50 among reachable
  songs, recovered share = full-run misses that become hits with the pool, remaining loss = reachable songs
  still missed (a retrieval gap of the CLAP ranker: encoder, query construction and the 1M-row candidate set),
  and the post-2017 minus <=2009 difference in hit@50 (joint group bootstrap).
Reproduction without new test touches: `run_all --reuse-runs` (run ids are stored in intervention.json).
"""
import json

from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import load_config
from evaluation.run import run_config
from experiments.temporal.common import (METHODS, POST_2017, REPO, SOURCES, bar_figure, boot_diff, boot_stat, by_era,
                                         era_table, fmt, hidden_records, load_split, md_table, temporal_dir,
                                         write_json, write_md)

CONFIGS = REPO / "experiments" / "autoresearch" / "configs"
CATALOGS = {"full": "full", "full+pool": "fullpool"}


def config_path(method, kind):
    return CONFIGS / f"temporal-{method}-{METHODS[method]}-ytm-test-{CATALOGS[kind]}.yaml"


def score_runs(allow_dirty=False) -> dict:
    """{method: {kind: run dir}} from fresh harness runs (logged test touches)."""
    out, log = {}, {}
    for m in METHODS:
        for kind in CATALOGS:
            cfg = load_config(config_path(m, kind))
            with gpu_slot("infer", label=cfg["name"]):
                run = run_config(cfg, allow_dirty=allow_dirty, test=True, repo=REPO)
            out.setdefault(m, {})[kind] = run.path
            log[cfg["name"]] = run.run_id
    temporal_dir("intervention_runs.json").write_text(json.dumps(log, indent=1, sort_keys=True))
    return out


def saved_runs() -> dict:
    """Run dirs recorded by the last `score_runs` (re-analysis without new test touches)."""
    log = json.loads(temporal_dir("intervention_runs.json").read_text())
    root = data_path("autoresearch", "runs")
    return {m: {k: root / log[load_config(config_path(m, k))["name"]] for k in CATALOGS} for m in METHODS}


def song_outcomes(examples, preds_full, preds_pool, maps, full_keys, pool_keys) -> list[dict]:
    """Hidden-song records with hit_full, hit_pool (top-50 membership), in_full, in_full_pool."""
    recs = hidden_records(examples, maps)
    for r in recs:
        r["hit_full"] = float(r["key"] in set(preds_full[r["example_id"]]))
        r["hit_pool"] = float(r["key"] in set(preds_pool[r["example_id"]]))
        r["in_full"] = r["key"] in full_keys
        r["in_full_pool"] = r["key"] in pool_keys
        r["recovered"] = r["hit_pool"] if not r["hit_full"] else None    # defined on full-run losses
        r["remaining_loss"] = 1.0 - r["hit_pool"] if r["in_full_pool"] else None
    return recs


def _pooled(rs, f):
    rs = [r for r in rs if r[f] is not None]
    return boot_stat([r[f] for r in rs], [r["group"] for r in rs], binary=True)


def _stats(recs, s) -> dict:
    col = SOURCES[s]
    new = [r for r in recs if r[col] in POST_2017]
    reach = [dict(r, reach_hit=r["hit_pool"] if r["in_full_pool"] else None, reach=float(r["in_full_pool"]),
                  reach_full=float(r["in_full"])) for r in recs]
    diff = lambda f, rs: boot_diff([r[f] for r in rs], [r["group"] for r in rs], [r[col] in POST_2017 for r in rs],
                                   [r[col] == "<=2009" for r in rs])
    return {"hit_full": by_era(recs, "hit_full", s, binary=True), "hit_full_pool": by_era(recs, "hit_pool", s, binary=True),
            "reachable_full": by_era(reach, "reach_full", s, binary=True),
            "reachable_full_pool": by_era(reach, "reach", s, binary=True),
            "hit_among_reachable": by_era(reach, "reach_hit", s, binary=True),
            "recovered_share": by_era(recs, "recovered", s, binary=True),
            "remaining_loss_in_catalog": by_era(recs, "remaining_loss", s, binary=True),
            "post2017": {f: _pooled(new, f) for f in ("hit_full", "hit_pool", "recovered", "remaining_loss")},
            "post2017_minus_le2009": {"hit_full_pool": diff("hit_pool", recs),
                                      "hit_among_reachable": diff("hit_pool", [r for r in recs if r["in_full_pool"]])}}


def run(sh, allow_dirty=False, reuse=False) -> dict:
    runs = saved_runs() if reuse else score_runs(allow_dirty)
    full_keys, pool_keys = set(sh.store("full").keys), set(sh.store("full+pool").keys)
    res, recs_of = {"run_ids": json.loads(temporal_dir("intervention_runs.json").read_text())}, {}
    for m, by_kind in runs.items():
        preds = {k: json.loads((p / "predictions.json").read_text()) for k, p in by_kind.items()}
        agg = {k: json.loads((p / "metrics.json").read_text())["aggregate"]["overall"] for k, p in by_kind.items()}
        examples = load_split("ytm-test", METHODS[m])
        recs = recs_of[m] = song_outcomes(examples, preds["full"], preds["full+pool"], sh.maps, full_keys, pool_keys)
        both = lambda f, rs: boot_stat([r[f] for r in rs], [r["group"] for r in rs], binary=True)
        reach = [r for r in recs if r["in_full_pool"]]
        res[m] = {"harness_overall": {k: {x: a[x] for x in ("recall@50", "hit_rate@5", "precision@5")}
                                      for k, a in agg.items()},
                  "songs": len(recs), "lost_by_pool": int(sum(r["hit_full"] and not r["hit_pool"] for r in recs)),
                  "overall": {"hit_full": both("hit_full", recs), "hit_full_pool": both("hit_pool", recs),
                              "reachable_full": boot_stat([float(r["in_full"]) for r in recs], [r["group"] for r in recs], binary=True),
                              "reachable_full_pool": boot_stat([float(r["in_full_pool"]) for r in recs], [r["group"] for r in recs], binary=True),
                              "hit_among_reachable_full_pool": both("hit_pool", reach)},
                  **{s: _stats(recs, s) for s in SOURCES}}
    write_json("intervention", res)
    md = ["# Intervention: adding the YTM pool songs missing from MPD (full vs full+pool), ytm-test", "",
          "Song-level hit@50 = top-50 membership in the harness predictions; n = hidden-song instances (example x "
          "song). 95% group-bootstrap CIs; `*` = Clopper-Pearson on the effective n (groups). Remaining loss = "
          "reachable songs still missed: a retrieval gap of the CLAP ranker, not an identified encoder effect.", "",
          "Caveat: the added pool holds only YTM eval songs (seeds, hidden songs, references), so `full+pool` is an "
          "answer-enriched catalog with almost no distractors; its numbers are an upper bound on what adding missing "
          "songs recovers. Pool rows are also distinguishable (popularity 0, empty artist).", ""]
    for m in METHODS:
        r, h = res[m], res[m]["harness_overall"]
        o = r["overall"]
        md += [f"## {m} ({METHODS[m]} mode)", "",
               md_table(["quantity", "full", "full+pool"],
                        [["harness recall@50 (per example)", fmt(h["full"]["recall@50"]), fmt(h["full+pool"]["recall@50"])],
                         ["song-level hit@50", fmt(o["hit_full"]), fmt(o["hit_full_pool"])],
                         ["reachable share (in scored catalog)", fmt(o["reachable_full"]), fmt(o["reachable_full_pool"])],
                         ["hit@50 among reachable (full+pool)", "", fmt(o["hit_among_reachable_full_pool"])],
                         ["songs lost by adding the pool", "", r["lost_by_pool"]]]), ""]
        for s in SOURCES:
            md += [f"### {s} era", "", era_table({"hit@50 full": r[s]["hit_full"], "hit@50 full+pool": r[s]["hit_full_pool"],
                                                 "reachable full+pool": r[s]["reachable_full_pool"],
                                                 "hit among reachable": r[s]["hit_among_reachable"],
                                                 "remaining loss (reachable)": r[s]["remaining_loss_in_catalog"]}, ""),
                   "", md_table(["post-2017 pooled", "value"], [[k, fmt(v)] for k, v in r[s]["post2017"].items()]
                                + [[f"post-2017 minus <=2009, {k}", fmt(v)] for k, v in r[s]["post2017_minus_le2009"].items()]), ""]
    write_md("intervention", "\n".join(md))
    figs = {}
    for m in METHODS:
        for s in SOURCES:
            f = f"intervention_{m}_{s}"
            bar_figure(f, {"full": res[m][s]["hit_full"], "full+pool": res[m][s]["hit_full_pool"]},
                       f"{m}: song-level hit@50 of hidden songs, full vs full+pool ({s} era)", "hit@50 (per song)")
            figs[f] = (f"{m} ({METHODS[m]} mode) on ytm-test: share of hidden songs in the top 50 with the MPD catalog "
                       f"alone vs with the YTM pool added, by {s} era, 95% group-bootstrap or exact CIs.")
    sc, o = res["seed_centroid"], res["seed_centroid"]["overall"]
    ni = sc["isrc"]["post2017"]
    d = sc["isrc"]["post2017_minus_le2009"]["hit_among_reachable"]
    rem = [v["mean"] for s in SOURCES for e, v in sc[s]["remaining_loss_in_catalog"].items() if e != "unknown"]
    answer = (f"Adding the pool makes post-2017 songs reachable (ISRC era: {ni['hit_full']['hits']}/{ni['hit_full']['n']} "
              f"to {ni['hit_pool']['hits']}/{ni['hit_pool']['n']} hits for seed_centroid), but at a "
              f"{o['hit_among_reachable_full_pool']['mean']:.0%} hit rate among reachable songs the ranker misses "
              f"{min(rem):.0%}-{max(rem):.0%} of reachable songs in every labelled era. Era differences in this residual "
              f"cannot be resolved (post-2017 minus <=2009 among reachable, ISRC: {fmt(d)}), and "
              f"{1 - o['reachable_full_pool']['mean']:.0%} of hidden songs remain unreachable even with the pool. "
              "clap_text recovers nothing. These with-pool numbers are an upper bound: the pool holds only YTM "
              "eval songs (an answer-enriched catalog).")
    e = {s: (sc[s]["hit_full"].get("<=2009"), sc[s]["post2017"]["hit_full"]) for s in SOURCES}
    topic = ("seed_centroid finds " + "; ".join(
        f"{s}: {n['hits']}/{n['n']} post-2017 hidden songs vs {old['hits']}/{old['n']} <=2009" for s, (old, n) in e.items())
        + f" in its top 50; {1 - o['reachable_full']['mean']:.0%} of hidden songs are not in the catalog at all.")
    return {"answer": answer, "figures": figs, "topic": topic}
