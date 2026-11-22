"""Drift inside the catalog window: mpd-dev quality by playlist last-modified year (2012-2017 in mpd-dev).

pid -> modified_at comes from `evaluation.mpd_playlists.iter_playlists` restricted to mpd-dev pids
(metadata, not labels). Methods are scored by the harness `evaluation.run.evaluate` (masked inputs, opaque
ids, per-n_seeds slices) without writing leaderboard rows: clap_text (prompt), seed_centroid (seeds), item_knn
(seeds, committed cooc config) and the title-match word-usage method. Trend test per method: OLS slope of
per-example P@5 on year and the 2017 minus 2013 difference, both with pid-group bootstrap CIs. modified_at is
the last edit, not creation, and years differ in era mix and composition, so a slope is descriptive only.
Also: era mix of each year's hidden songs (both sources; catalog labels only, no ytm-test touch).
"""
import json
from datetime import datetime, timezone


from autoresearch.paths import data_path
from evaluation.mpd_playlists import iter_playlists
from experiments.temporal.common import (IN_WINDOW, SOURCES, bar_figure, boot_diff, boot_slope, boot_stat, era_label,
                                         era_maps, fmt, knn_spec, load_split, md_table, temporal_dir, write_json,
                                         write_md)

RUNS = {"clap_text": ("experiments.autoresearch.methods.baselines:clap_text", "prompt", {}),
        "seed_centroid": ("experiments.autoresearch.methods.baselines:seed_centroid", "seeds", {}),
        "item_knn": knn_spec(),
        "title_match": ("experiments.autoresearch.methods.title:title_match", "prompt", {"alpha": 0.0, "m": 20, "p": 1.0})}
METRICS = ("precision@5", "hit_rate@5")


def dev_years(pids) -> dict[int, int]:
    """pid -> UTC year of modified_at (cached under the temporal data dir)."""
    path = temporal_dir("dev_modified_at.json")
    want = sorted(set(int(p) for p in pids))
    cached = json.loads(path.read_text()) if path.exists() else {}
    if sorted(int(p) for p in cached) != want:
        wanted, cached = set(want), {}
        for p in iter_playlists(data_path("mpd", "archive.zip")):
            if p.pid in wanted:
                cached[str(p.pid)] = p.modified_at
        path.write_text(json.dumps(cached, sort_keys=True))
    return {int(p): datetime.fromtimestamp(int(t), timezone.utc).year for p, t in cached.items()}


def score(sh, name) -> dict:
    """Harness per-example metrics on mpd-dev (catalog full, seed 0), shared with encoder_gap via `sh.harness`."""
    return sh.harness(name, *RUNS[name])[0]


def era_mix(examples, years, maps) -> dict:
    """{source: {year: {era: share of the year's unique (pid, hidden key) pairs, CI over pids}}}."""
    pairs = sorted({(e.meta["pid"], k) for e in examples for k in set(e.hidden_keys) - set(e.seed_keys)})
    out = {}
    for s in SOURCES:
        out[s] = {}
        for y in sorted(set(years.values())):
            sub = [(p, k) for p, k in pairs if years[p] == y]
            labels = [era_label(maps[s], k) for _, k in sub]
            groups = [p for p, _ in sub]
            out[s][y] = {e: boot_stat([float(x == e) for x in labels], groups)
                         for e in sorted(set(labels), key=lambda e: (e not in IN_WINDOW, e))}
    return out


def run(sh) -> dict:
    examples = load_split("mpd-dev")
    years = dev_years([e.meta["pid"] for e in examples])
    res = {"n_playlists_per_year": {}, "by_year": {}, "overall": {}}
    for y in sorted(set(years.values())):
        res["n_playlists_per_year"][y] = sum(v == y for v in years.values())
    for name in RUNS:
        per_ex = score(sh, name)
        ids = sorted(per_ex)
        yr = {i: years[int(per_ex[i]["group"].split(":")[1])] for i in ids}
        res["overall"][name] = {m: boot_stat([per_ex[i][m] for i in ids], [per_ex[i]["group"] for i in ids])
                                for m in METRICS}
        res["by_year"][name] = {m: {y: boot_stat([per_ex[i][m] for i in ids if yr[i] == y],
                                                 [per_ex[i]["group"] for i in ids if yr[i] == y])
                                    for y in sorted(set(yr.values()))} for m in METRICS}
        p5, grp = [per_ex[i]["precision@5"] for i in ids], [per_ex[i]["group"] for i in ids]
        res.setdefault("trend", {})[name] = {
            "slope_per_year": boot_slope([yr[i] for i in ids], p5, grp),
            "p5_2017_minus_2013": boot_diff(p5, grp, [yr[i] == 2017 for i in ids], [yr[i] == 2013 for i in ids])}
    res["era_mix"] = era_mix(examples, years, era_maps(False))
    write_json("mpd_years", res)
    yrs = sorted(res["n_playlists_per_year"])
    rows = [[y, res["n_playlists_per_year"][y]] + [fmt(res["by_year"][n][m].get(y)) for n in RUNS for m in METRICS]
            for y in yrs]
    mix_rows = [[y] + [fmt(res["era_mix"][s][y].get(e), 2) for s in SOURCES for e in IN_WINDOW] for y in yrs]
    md = ["# mpd-dev quality by playlist last-modified year (drift inside the catalog window)", "",
          "Harness per-example metrics (catalog full), 95% bootstrap CIs over playlists.", "",
          md_table(["method", "P@5 overall", "Hit@5 overall"],
                   [[n, fmt(res["overall"][n]["precision@5"], 4), fmt(res["overall"][n]["hit_rate@5"], 4)] for n in RUNS]),
          "", md_table(["year", "playlists"] + [f"{n} {m}" for n in RUNS for m in METRICS], rows), "",
          "## Trend tests (P@5; pid-group bootstrap)", "",
          md_table(["method", "OLS slope per year [95% CI]", "2017 minus 2013 [95% CI]"],
                   [[n, _sl(res["trend"][n]["slope_per_year"]), fmt(res["trend"][n]["p5_2017_minus_2013"], 4)]
                    for n in RUNS]), "",
          "## Era mix of each year's hidden songs (share of unique pid x song pairs; remaining share: other/unknown)", "",
          md_table(["year"] + [f"{s} {e}" for s in SOURCES for e in IN_WINDOW], mix_rows)]
    write_md("mpd_years", "\n".join(md))
    cats = [str(y) for y in yrs]
    restr = lambda d: {str(y): v for y, v in d.items()}
    bar_figure("mpd_years_p5", {n: restr(res["by_year"][n]["precision@5"]) for n in RUNS},
               "mpd-dev P@5 by playlist last-modified year", "P@5", cats=cats)
    bar_figure("mpd_years_era_mix", {e: {str(y): res["era_mix"]["isrc"][y].get(e) for y in yrs} for e in IN_WINDOW},
               "Era mix of mpd-dev hidden songs by playlist year (isrc era)", "share of hidden songs", cats=cats)
    figs = {"mpd_years_p5": "mpd-dev P@5 by playlist last-modified year for clap_text (prompt), seed_centroid (seeds), "
                            "item_knn (seeds) and title_match (prompt), 95% bootstrap CIs over playlists.",
            "mpd_years_era_mix": "Share of each year's mpd-dev hidden songs by ISRC release era (CIs over playlists); "
                                 "newer playlists hold newer songs."}
    parts = []
    for n in ("seed_centroid", "item_knn", "clap_text"):
        t = res["trend"][n]["slope_per_year"]
        dd = res["trend"][n]["p5_2017_minus_2013"]
        verdict = "no reliable trend" if t["lo"] <= 0 <= t["hi"] else ("declines" if t["hi"] < 0 else "rises")
        if verdict != "no reliable trend" and dd["lo"] <= 0 <= dd["hi"]:
            verdict += " by the slope test only (the 2017 minus 2013 CI includes 0)"
        parts.append(f"{n} {verdict} (P@5 slope {_sl(t)} per year; 2017 minus 2013 {fmt(dd, 4)})")
    answer = ("Within the window (2012-2017 playlists): " + "; ".join(parts) + ". modified_at is the last edit and "
              "the year groups differ in era mix, so slopes are descriptive, not causal.")
    return {"answer": answer, "figures": figs}


def _sl(t) -> str:
    return f"{t['slope']:+.5f} [{t['lo']:+.5f}, {t['hi']:+.5f}]"   # 5 decimals: clap_text CIs touch 0
