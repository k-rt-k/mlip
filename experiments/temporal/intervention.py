"""Q2 intervention: add the 1,741 YTM pool songs missing from MPD to the catalog and re-score ytm-test.

Each method is scored by the harness (`evaluation.run.run_config(..., test=True)`, which logs the test
touch and a leaderboard row) on `full` and on `full+pool`. From each run's predictions.json (top-50 keys,
seed keys dropped), per hidden song: hit under full, hit under full+pool. Per era (both sources), pooled
over hidden songs with group-bootstrap CIs:
  recall@50 full / full+pool, recovered share = full-run losses that become hits with the pool,
  remaining losses among in-catalog post-2017 songs (in full+pool, still missed) = the encoder gap.
"""
import json

from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import load_config
from evaluation.run import run_config
from experiments.temporal.common import (METHODS, POST_2017, REPO, SOURCES, bar_figure, boot_stat, by_era,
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


def _stats(recs, s) -> dict:
    new = [r for r in recs if r[SOURCES[s]] in POST_2017]
    pooled = lambda rs, f: boot_stat([r[f] for r in rs if r[f] is not None], [r["group"] for r in rs if r[f] is not None])
    return {"recall_full": by_era(recs, "hit_full", s), "recall_full_pool": by_era(recs, "hit_pool", s),
            "recovered_share": by_era(recs, "recovered", s), "remaining_loss_in_catalog": by_era(recs, "remaining_loss", s),
            "post2017": {f: pooled(new, f) for f in ("hit_full", "hit_pool", "recovered", "remaining_loss")}}


def run(sh, allow_dirty=False, reuse=False) -> dict:
    runs = saved_runs() if reuse else score_runs(allow_dirty)
    full_keys, pool_keys = set(sh.store("full").keys), set(sh.store("full+pool").keys)
    res, recs_of = {}, {}
    for m, by_kind in runs.items():
        preds = {k: json.loads((p / "predictions.json").read_text()) for k, p in by_kind.items()}
        agg = {k: json.loads((p / "metrics.json").read_text())["aggregate"]["overall"] for k, p in by_kind.items()}
        examples = load_split("ytm-test", METHODS[m])
        recs = recs_of[m] = song_outcomes(examples, preds["full"], preds["full+pool"], sh.maps, full_keys, pool_keys)
        res[m] = {"harness_overall": {k: {x: a[x] for x in ("recall@50", "hit_rate@5", "precision@5")}
                                      for k, a in agg.items()},
                  "songs": len(recs), "lost_by_pool": int(sum(r["hit_full"] and not r["hit_pool"] for r in recs)),
                  "overall": {f: boot_stat([r[f] for r in recs], [r["group"] for r in recs]) for f in ("hit_full", "hit_pool")},
                  **{s: _stats(recs, s) for s in SOURCES}}
    write_json("intervention", res)
    md = ["# Intervention: adding the YTM pool songs missing from MPD (full vs full+pool), ytm-test", "",
          "Per hidden song (pooled), top-50 membership in the harness predictions; 95% group-bootstrap CIs.", ""]
    for m, r in res.items():
        h = r["harness_overall"]
        md += [f"## {m} ({METHODS[m]} mode): harness recall@50 full {fmt(h['full']['recall@50'])}, "
               f"full+pool {fmt(h['full+pool']['recall@50'])}; songs lost by adding the pool: {r['lost_by_pool']}", ""]
        for s in SOURCES:
            md += [f"### {s} era", "", era_table({"recall full": r[s]["recall_full"],
                                                 "recall full+pool": r[s]["recall_full_pool"],
                                                 "recovered share": r[s]["recovered_share"],
                                                 "remaining loss (in catalog)": r[s]["remaining_loss_in_catalog"]}, ""),
                   "", md_table(["post-2017 pooled", "value"], [[k, fmt(v)] for k, v in r[s]["post2017"].items()]), ""]
    write_md("intervention", "\n".join(md))
    figs = {}
    for m in res:
        for s in SOURCES:
            f = f"intervention_{m}_{s}"
            bar_figure(f, {"full": res[m][s]["recall_full"], "full+pool": res[m][s]["recall_full_pool"]},
                       f"{m}: recall@50 of hidden songs, full vs full+pool ({s} era)", "recall@50 (per song)")
            figs[f] = (f"{m} ({METHODS[m]} mode) on ytm-test: share of hidden songs in the top 50 with the MPD catalog "
                       f"alone vs with the YTM pool added, by {s} era, 95% group-bootstrap CIs.")
    sc = res["seed_centroid"]
    absent = sum(not r["in_full"] for r in recs_of["seed_centroid"]) / len(recs_of["seed_centroid"])
    rem = [v["mean"] for s in SOURCES for e, v in sc[s]["remaining_loss_in_catalog"].items() if e != "unknown"]
    answer = (f"{absent:.0%} of ytm-test hidden songs are absent from MPD, yet adding the pool only moves seed_centroid "
              f"per-song recall@50 from {fmt(sc['overall']['hit_full'])} to {fmt(sc['overall']['hit_pool'])} "
              "(post-2017, " + "; ".join(f"{s}: {fmt(sc[s]['post2017']['hit_full'])} -> {fmt(sc[s]['post2017']['hit_pool'])}"
                                         for s in SOURCES)
              + f"). Among in-catalog songs of every labelled era {min(rem):.0%}-{max(rem):.0%} are still missed, so "
              "after the catalog fix the remaining loss is a retrieval (encoder) gap that is not specific to new music; "
              "clap_text recovers nothing.")
    return {"answer": answer, "figures": figs}
