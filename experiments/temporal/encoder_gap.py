"""Q1b encoder gap: for hidden songs that ARE in the scored catalog, how well are they ranked, by era?

CLAP methods seed_centroid (seeds) and clap_text (prompt) are components of the deployed retrieval arm
(deployed_fusion = evaluation_app Catalog.shortlist blends them); queries from mode-masked inputs via the
baseline helpers, ranks from `evaluation.hidden_ranks` (rank <= 50 agrees with the scorer's hit@50).
item_knn (co-occurrence, committed cooc-knn-seeds-a0.3-g0.5 config) is a non-CLAP contrast with ~25x the
hit rate, scored by the harness on mpd-dev (top-50 membership; no ranks beyond 50).
Slices: (a) mpd-dev on `full`, eras inside the catalog window; (b) ytm-test on `full+pool`, all eras.
Control: `regression.logit` of hit@50 on era + z-scored log1p(train occurrences) (+ seed-era match in seeds
mode); ytm-test is fitted on era-labelled songs only, without in_mpd_catalog (collinear with the unlabelled
pool rows and with zero occurrences).
"""
import hashlib
import json
from collections import Counter

import numpy as np

from autoresearch.gpu_lock import gpu_slot
from autoresearch.provenance import file_hash
from evaluation.hidden_ranks import hidden_ranks
from evaluation.run import split_path
from experiments.temporal.common import (ERA_ORDER, IN_WINDOW, METHODS, SOURCES, bar_figure, boot_stat, build_queries,
                                         by_era, era_label, era_table, fmt, hidden_records, knn_spec, load_split,
                                         md_table, temporal_dir, write_json, write_md)
from experiments.temporal.era_robustness import md as robustness_md, robustness, verdict as robust_verdict
from experiments.temporal.regression import MIN_ERA_HITS, REG_BOOT, REG_C, logit

SLICES = {"mpd-dev": ("mpd-dev", "full", IN_WINDOW), "ytm-test": ("ytm-test", "full+pool", None)}
MODES = {**METHODS, "item_knn": "seeds"}


def _cache_path(split, kind, method, store):
    stamp = hashlib.sha256(json.dumps([file_hash(split_path(split)), kind, method, len(store.ids),
                                       hashlib.sha256("\n".join(store.ids).encode()).hexdigest()]).encode())
    return temporal_dir("ranks", f"{split}-{kind}-{method}-{stamp.hexdigest()[:12]}.json")


def ranks_for(sh, split, kind, method) -> dict[str, dict[str, int | None]]:
    """{example_id: {hidden_key: rank | None}} for `method` on `split` x `kind` (cached on disk)."""
    store, mode = sh.store(kind), METHODS[method]
    path = _cache_path(split, kind, method, store)
    if path.exists():
        return json.loads(path.read_text())
    examples = load_split(split, mode)
    with gpu_slot("infer", label=f"temporal-{method}"):
        kept, q = build_queries(examples, mode, store, encode=sh.encoder() if mode == "prompt" else None)
        ranks = hidden_ranks(q, kept, store)
    out = {e.example_id: r for e, r in zip(kept, ranks)}
    path.write_text(json.dumps(out, sort_keys=True))
    return out


def key_occurrences(store) -> dict[str, int]:
    """Max training-playlist occurrences over the rows of each recording key."""
    occ: dict[str, int] = {}
    for k, o in zip(store.keys, store.occurrences.tolist()):
        if o > occ.get(k, -1):
            occ[k] = o
    return occ


def _modal(labels) -> str | None:
    c = Counter(x for x in labels if x != "unknown")
    return min(c, key=lambda x: (-c[x], x)) if c else None   # ties -> alphabetically first label


def knn_ranks(sh) -> dict[str, dict[str, int | None]]:
    """item_knn on mpd-dev: rank within the harness top 50, 51 for an in-catalog song outside it, None if absent."""
    spec, mode, extra = knn_spec()
    _, preds = sh.harness("item_knn", spec, mode, extra)
    present = set(sh.store("full").keys)
    out = {}
    for e in load_split("mpd-dev", mode):
        pos = {k: i + 1 for i, k in enumerate(preds[e.example_id])}
        out[e.example_id] = {k: pos.get(k, 51) if k in present else None for k in e.hidden_keys}
    return out


def records(sh, split, kind, method) -> list[dict]:
    """Hidden-song records with rank, hit50, rr, log_occ, in_mpd_catalog and seed-era match per source.
    item_knn ranks are known only inside the top 50, so its rank / rr fields are None."""
    knn = method == "item_knn"
    ranks = knn_ranks(sh) if knn else ranks_for(sh, split, kind, method)
    examples = [e for e in load_split(split, MODES[method]) if e.example_id in ranks]
    store, maps = sh.store(kind), sh.maps
    occ, full = key_occurrences(store), set(sh.store("full").keys)
    out = []
    for r in hidden_records(examples, maps):
        rank = ranks[r["example_id"]].get(r["key"])
        if rank is None:            # not in the scored catalog: catalog gap, not encoder gap
            continue
        r.update(rank=None if knn else rank, hit50=float(rank <= 50), rr=None if knn else 1.0 / rank,
                 log_occ=float(np.log1p(occ.get(r["key"], 0))), in_mpd_catalog=float(r["key"] in full),
                 labelled={s: r[c] != "unknown" for s, c in SOURCES.items()})
        out.append(r)
    seeds = {e.example_id: e.seed_keys for e in examples}
    for s, col in SOURCES.items():
        modal = {i: _modal(era_label(maps[s], k) for k in ks) for i, ks in seeds.items()}
        for r in out:
            r[f"seed_match_{s}"] = float(modal[r["example_id"]] is not None and modal[r["example_id"]] == r[col])
    return out


def crosstab(recs, s) -> dict:
    """hit@50 by (MPD row vs pool row) x (era-labelled vs unlabelled) for one era source."""
    out = {}
    for row in ("mpd", "pool"):
        for lab in ("labelled", "unknown"):
            sub = [r for r in recs if bool(r["in_mpd_catalog"]) == (row == "mpd") and r["labelled"][s] == (lab == "labelled")]
            if sub:
                out[f"{row} row, {lab}"] = boot_stat([r["hit50"] for r in sub], [r["group"] for r in sub], binary=True)
    return out


def analyse(recs, eras, seeds_mode, ytm) -> dict:
    out = {}
    extra = {"log1p_occ": "log_occ"}
    for s in SOURCES:
        col = SOURCES[s]
        sub = [r for r in recs if eras is None or r[col] in eras]
        mpd_rows = [r for r in sub if r["in_mpd_catalog"]]
        fit_eras = [e for e in ERA_ORDER if e != "unknown" and (eras is None or e in eras)]
        out[s] = {"hit50": by_era(sub, "hit50", s, binary=True), "hit50_in_mpd": by_era(mpd_rows, "hit50", s, binary=True),
                  "mrr": by_era(sub, "rr", s), "median_rank": by_era(sub, "rank", s, fn=np.median),
                  "logit": logit(sub, col, fit_eras, {**extra, **({"seed_era_match": f"seed_match_{s}"} if seeds_mode else {})})}
        if ytm:
            out[s]["crosstab"] = crosstab(recs, s)
    out["overall"] = {"hit50": boot_stat([r["hit50"] for r in recs], [r["group"] for r in recs], binary=True),
                      "n": len(recs)}
    return out


def _md(res) -> str:
    md = ["# Encoder gap: ranking quality of in-catalog hidden songs, by release era", "",
          "Song-level hit@50 (hits/n; n = hidden-song instances, example x song, in the scored catalog), MRR and median "
          "key-level rank with 95% group-bootstrap CIs (mpd-dev: pid; ytm-test: source playlist or prompt); `*` = "
          "Clopper-Pearson on the effective n (groups) for 0/n, n/n or n<30 cells. item_knn: hit@50 only.",
          f"Regression: log-odds (odds ratio for era terms), era dummies vs <=2009, z-scored log1p(occurrences), L2 "
          f"C={REG_C}, {REG_BOOT} group-bootstrap refits; not fitted unless every era cell has >= {MIN_ERA_HITS} hits. "
          "A negative log1p_occ coefficient means popular hidden songs are less often in the top 50 at equal era "
          "(plausible causes: broader playlist contexts of popular songs, hubness; key occurrences are the max over "
          "rows; unverified).", ""]
    for sl, by_m in res.items():
        for m, a in by_m.items():
            md += [f"## {sl} / {m} ({MODES[m]} mode), overall hit@50 {fmt(a['overall']['hit50'], 4)}", ""]
            for s in SOURCES:
                cols = {"hit@50": a[s]["hit50"], "hit@50 (MPD rows only)": a[s]["hit50_in_mpd"]}
                if m != "item_knn":
                    cols.update({"MRR": a[s]["mrr"], "median rank": a[s]["median_rank"]})
                md += [f"### {s} era", "", era_table(cols, "", 4), ""]
                if "crosstab" in a[s]:
                    md += ["Cross-tab (row source x era label):", "",
                           md_table(["cell", "hit@50"], [[k, fmt(v)] for k, v in a[s]["crosstab"].items()]), ""]
                lg = a[s]["logit"]
                if "coef" in lg:
                    md += [md_table(["feature", "log-odds [95% CI]", "odds ratio [95% CI]"],
                                    [[k, fmt(v), fmt(lg["odds_ratio"].get(k), 2) if k in lg["odds_ratio"] else ""]
                                     for k, v in lg["coef"].items()]), ""]
                else:
                    md += [f"Regression {lg['note']} (era hits: {lg['era_hits']}).", ""]
    return "\n".join(md)


def _or(a, s, era="2014-17"):
    lg = a[s]["logit"]
    return lg.get("odds_ratio", {}).get(f"era={era}")


def run(sh) -> dict:
    res = {}
    for sl, (split, kind, eras) in SLICES.items():
        methods = list(MODES) if sl == "mpd-dev" else list(METHODS)
        res[sl] = {}
        for m in methods:
            recs = records(sh, split, kind, m)
            res[sl][m] = analyse(recs, eras, MODES[m] == "seeds", sl == "ytm-test")
            if sl == "mpd-dev" and m != "clap_text":   # clap_text has too few hits to fit
                res[sl][m]["robustness"] = robustness([r for r in recs if r["era_isrc"] in eras or
                                                       r["era_deezer"] in eras], MODES[m] == "seeds")
                res[sl][m]["robustness"]["verdict"] = robust_verdict(res[sl][m]["robustness"])
    write_json("encoder_gap", res)
    write_md("encoder_gap", _md(res) + "\n\n## Era-effect robustness (mpd-dev)\n\n" + "\n".join(
        robustness_md(res["mpd-dev"][m]["robustness"], m) for m in res["mpd-dev"] if "robustness" in res["mpd-dev"][m]))
    figs = {}
    for sl in SLICES:
        for s in SOURCES:
            f = f"encoder_gap_{sl}_{s}"
            series = {m: res[sl][m][s]["hit50"] for m in res[sl]}
            if sl == "ytm-test":
                series["seed_centroid, MPD rows only"] = res[sl]["seed_centroid"][s]["hit50_in_mpd"]
            bar_figure(f, series, f"hit@50 of in-catalog hidden songs, {sl} ({s} era)", "hit@50")
            figs[f] = (f"Song-level hit@50 of hidden songs present in the scored catalog ({SLICES[sl][1]}), {sl}, by {s} "
                       "era: " + ", ".join(series) + "; 95% group-bootstrap or exact CIs.")
    d, y = res["mpd-dev"], res["ytm-test"]["seed_centroid"]
    sc_or = _or(d["seed_centroid"], "isrc")
    ruled = f" (odds declines larger than {1 - sc_or['lo']:.0%} ruled out)" if sc_or and sc_or["lo"] < 1 else ""
    ct = y["isrc"]["crosstab"]
    new = [y["isrc"]["hit50"].get(e) for e in ("2018-20", "2021+")]
    def verdict(m):
        parts = []
        for src in SOURCES:
            o = _or(d[m], src)
            if o:
                v = "lower" if o["hi"] < 1 else "higher" if o["lo"] > 1 else "no detectable difference"
                parts.append(f"{src} {fmt(o, 2)} ({v})")
        return "; ".join(parts)
    rk, rs = d["item_knn"]["robustness"], d["seed_centroid"]["robustness"]
    hk = {src: rk["fits"][f"all labelled / {src}"]["hit50"] for src in SOURCES}
    vk, reis = rk["verdict"], rk["reissue_share"]
    unadj = "; ".join(f"{src} {fmt(hk[src].get('<=2009'), 3)} vs {fmt(hk[src].get('2014-17'), 3)}" for src in SOURCES)
    if vk["flexible_direction"] in ("lower", "higher"):
        lo, hi = vk["flexible_or_range"]
        knn = (f"with flexible popularity control (deciles or spline) item_knn ranks 2014-17 songs {vk['flexible_direction']} "
               f"than <=2009 songs of equal popularity under both era sources and on the both-labels subset (odds ratios "
               f"{lo:.2f}-{hi:.2f}); the single linear popularity term under-adjusts (ISRC {fmt(_or(d['item_knn'], 'isrc'), 2)}, "
               f"Deezer {fmt(_or(d['item_knn'], 'deezer'), 2)}), which together with the more popular Deezer subsample "
               "explains the earlier source divergence. Popularity is partly a mediator (MPD playlists are mostly from "
               "2017), so this is a conditional association of the co-occurrence ranker, not a causal era effect")
    else:
        knn = ("the popularity-adjusted odds ratio is not robust across era sources or popularity models; not evidence "
               "of an era effect")
    seed = "" if rs["verdict"]["flexible_direction"] != "none" else "; the null holds under decile and spline popularity too"
    answer = ("No evidence that CLAP ranks newer in-window songs worse: on mpd-dev the 2014-17 vs <=2009 odds ratio of "
              f"seed_centroid hit@50 at equal popularity is {verdict('seed_centroid')}{ruled}{seed}. Co-occurrence "
              f"(item_knn, ~25x the hits): unadjusted hit@50 for <=2009 vs 2014-17 is {unadj}; {knn}. Visible reasons the "
              "sources diverge: Deezer dates cover a 2% random catalog subsample whose hidden songs are more popular "
              "(higher hit rates), and ISRC 2014-17 can include re-registered reissues, though only "
              f"{reis['deezer_before_2014']}/{reis['n_keys']} both-labelled ISRC-2014-17 recordings are Deezer-dated "
              "before 2014. The post-2017 encoder question stays unresolved for lack of power (ytm-test seed_centroid "
              "post-2017 hits: " + ", ".join(f"{v['hits']}/{v['n']}" for v in new if v) + "). Unlabelled "
              f"pool songs are retrieved far more often ({fmt(ct.get('pool row, unknown'), 2)}) than labelled pool songs "
              f"({fmt(ct.get('pool row, labelled'), 2)}) or MPD rows ({fmt(ct.get('mpd row, labelled'), 2)}), likely an "
              "artifact of the answer-enriched pool: it holds only YTM eval songs (few distractors), and its clips come "
              "from the same YTM embedding pipeline as the seed vectors, while MPD rows come from Deezer previews.")
    return {"answer": answer, "figures": figs}
