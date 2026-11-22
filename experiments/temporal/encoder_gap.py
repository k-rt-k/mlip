"""Q1b encoder gap: for hidden songs that ARE in the scored catalog, how well does CLAP rank them, by era?

Methods seed_centroid (seeds) and clap_text (prompt), queries from mode-masked inputs via the baseline
helpers; ranks from `evaluation.hidden_ranks` (rank <= 50 agrees with the scorer's hit@50).
Slices: (a) mpd-dev on `full`, eras inside the catalog window; (b) ytm-test on `full+pool`, all eras.
Control: L2-light logistic regression of hit@50 on era dummies (ref <=2009), log1p(train occurrences),
in_mpd_catalog and seed-era match (seeds mode), with group-bootstrap CIs on the coefficients.
"""
import hashlib
import json
from collections import Counter

import numpy as np

from autoresearch.gpu_lock import gpu_slot
from autoresearch.provenance import file_hash
from evaluation.hidden_ranks import hidden_ranks
from evaluation.run import split_path
from experiments.temporal.common import (IN_WINDOW, METHODS, SOURCES, bar_figure, boot_stat, build_queries, by_era,
                                         era_label, era_table, fmt, hidden_records, load_split, md_table,
                                         temporal_dir, write_json, write_md)

SLICES = {"mpd-dev": ("mpd-dev", "full", IN_WINDOW), "ytm-test": ("ytm-test", "full+pool", None)}
REG_BOOT = 200
REG_C = 10.0
MIN_POS = 20      # fewer hits than this: the regression is not fitted (separation, meaningless CIs)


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


def records(sh, split, kind, method) -> list[dict]:
    """Hidden-song records with rank, hit50, rr, log_occ, in_mpd_catalog and seed-era match per source."""
    ranks = ranks_for(sh, split, kind, method)
    examples = [e for e in load_split(split, METHODS[method]) if e.example_id in ranks]
    store, maps = sh.store(kind), sh.maps
    occ, full = key_occurrences(store), set(sh.store("full").keys)
    out = []
    for r in hidden_records(examples, maps):
        rank = ranks[r["example_id"]].get(r["key"])
        if rank is None:            # not in the scored catalog: catalog gap, not encoder gap
            continue
        r.update(rank=rank, hit50=float(rank <= 50), rr=1.0 / rank, log_occ=float(np.log1p(occ.get(r["key"], 0))),
                 in_mpd_catalog=float(r["key"] in full))
        out.append(r)
    seeds = {e.example_id: e.seed_keys for e in examples}
    for s, col in SOURCES.items():
        modal = {i: _modal(era_label(maps[s], k) for k in ks) for i, ks in seeds.items()}
        for r in out:
            r[f"seed_match_{s}"] = float(modal[r["example_id"]] is not None and modal[r["example_id"]] == r[col])
    return out


def logit(recs, source, eras, seeds_mode, *, n_boot=REG_BOOT, seed=0) -> dict:
    """Coefficients (log-odds) with group-bootstrap 95% CIs; constant features are dropped."""
    from sklearn.linear_model import LogisticRegression
    col = SOURCES[source]
    levels = [e for e in eras if e != "<=2009"]
    names = [f"era={e}" for e in levels] + ["log1p_occ", "in_mpd_catalog"] + (["seed_era_match"] if seeds_mode else [])
    X = np.array([[float(r[col] == e) for e in levels] + [r["log_occ"], r["in_mpd_catalog"]]
                  + ([r[f"seed_match_{source}"]] if seeds_mode else []) for r in recs])
    y = np.array([r["hit50"] for r in recs])
    keep = [j for j in range(X.shape[1]) if X[:, j].std() > 0]
    X, names = X[:, keep], [names[j] for j in keep]
    if y.sum() < MIN_POS:
        return {"n": len(y), "hits": int(y.sum()), "note": f"fewer than {MIN_POS} hits; not fitted"}
    fit = lambda Xs, ys: LogisticRegression(C=REG_C, max_iter=2000).fit(Xs, ys).coef_[0]
    coef = fit(X, y)
    groups = np.array([r["group"] for r in recs])
    labels = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in labels}
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        rows = np.concatenate([idx[g] for g in rng.choice(labels, len(labels))])
        if len(set(y[rows])) == 2:
            boots.append(fit(X[rows], y[rows]))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"n": len(y), "n_groups": len(labels), "n_boot": len(boots), "C": REG_C,
            "coef": {n: {"mean": float(c), "lo": float(a), "hi": float(b)} for n, c, a, b in zip(names, coef, lo, hi)}}


def analyse(recs, eras, seeds_mode) -> dict:
    out = {}
    for s in SOURCES:
        sub = [r for r in recs if eras is None or r[SOURCES[s]] in eras]
        mpd_rows = [r for r in sub if r["in_mpd_catalog"]]   # MPD preview audio only (no YTM-clip pool rows)
        out[s] = {"hit50": by_era(sub, "hit50", s), "hit50_in_mpd": by_era(mpd_rows, "hit50", s),
                  "mrr": by_era(sub, "rr", s),
                  "median_rank": by_era(sub, "rank", s, fn=np.median),
                  "logit": logit(sub, s, sorted({r[SOURCES[s]] for r in sub}), seeds_mode)}
    out["overall"] = {"hit50": boot_stat([r["hit50"] for r in recs], [r["group"] for r in recs]),
                      "n": len(recs)}
    return out


def _md(res) -> str:
    md = ["# Encoder gap: CLAP ranking quality of in-catalog hidden songs, by release era", "",
          "hit@50 / MRR / median key-level rank with 95% group-bootstrap CIs (mpd-dev: pid; ytm-test: source "
          f"playlist or prompt). Logistic regression: log-odds, L2 C={REG_C}, {REG_BOOT} group-bootstrap refits.", ""]
    for sl, by_m in res.items():
        for m, a in by_m.items():
            md += [f"## {sl} / {m} ({METHODS[m]} mode), overall hit@50 {fmt(a['overall']['hit50'])} "
                   f"(n={a['overall']['n']})", ""]
            for s in SOURCES:
                md += [f"### {s} era", "", era_table({"hit@50": a[s]["hit50"], "hit@50 (MPD rows only)": a[s]["hit50_in_mpd"],
                                                     "MRR": a[s]["mrr"],
                                                     "median rank": a[s]["median_rank"]}, "", 3), ""]
                lg = a[s]["logit"]
                if "coef" in lg:
                    md += [md_table(["feature", "log-odds [95% CI]"], [[k, fmt(v)] for k, v in lg["coef"].items()]), ""]
                else:
                    md += [f"Regression: {lg['note']} (hits={lg['hits']}).", ""]
    return "\n".join(md)


def run(sh) -> dict:
    res = {}
    for sl, (split, kind, eras) in SLICES.items():
        res[sl] = {m: analyse(records(sh, split, kind, m), eras, METHODS[m] == "seeds") for m in METHODS}
    write_json("encoder_gap", res)
    write_md("encoder_gap", _md(res))
    figs = {}
    for sl in SLICES:
        for s in SOURCES:
            f = f"encoder_gap_{sl}_{s}"
            series = {m: res[sl][m][s]["hit50"] for m in METHODS}
            if sl == "ytm-test":
                series["seed_centroid, MPD rows only"] = res[sl]["seed_centroid"][s]["hit50_in_mpd"]
            bar_figure(f, series,
                       f"hit@50 of in-catalog hidden songs, {sl} ({s} era)", "hit@50")
            figs[f] = (f"hit@50 of hidden songs present in the scored catalog ({SLICES[sl][1]}), {sl}, by {s} era, "
                       "seed_centroid (seeds) vs clap_text (prompt)" + (", plus seed_centroid on songs in the MPD catalog only"
                       if sl == "ytm-test" else "") + ", 95% group-bootstrap CIs.")
    y, d = res["ytm-test"]["seed_centroid"], res["mpd-dev"]["seed_centroid"]
    era_list = lambda t: ", ".join(f"{e} {fmt(v, 3)}" for e, v in t.items())
    answer = ("No in-window decline: mpd-dev seed_centroid hit@50 by ISRC era " + era_list(d["isrc"]["hit50"])
              + "; on ytm-test, songs in the MPD catalog (ISRC era) " + era_list(y["isrc"]["hit50_in_mpd"])
              + ". Hit rates are too low (clap_text ~0) to resolve an era effect for post-2017 songs; pool-only "
              "(YTM-clip) songs score far higher than MPD rows, an audio-source effect, not an era effect.")
    return {"answer": answer, "figures": figs}
