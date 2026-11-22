"""Q3 word usage: do post-2017 music terms exist in the MPD vocabulary, and how does CLAP handle them?

(a) Train-title document frequency of each frozen trend term (normalised substring match, plus a
    whole-token variant) in MPD training playlists, with the modified_at years of the matches.
(b) CLAP text retrieval on `full+pool` for each term and its pre-2017 paraphrase: mean top-10 similarity,
    era mix of the top 50 (both sources), post-2017 share of the top 50, Jaccard of the two top-50 key sets;
    trend - paraphrase paired differences with bootstrap CIs over the 20 pairs.
"""
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import yaml

from autoresearch.gpu_lock import gpu_slot
from evaluation.run_context import make_ranker
from evaluation.train_matrix import load_train_matrix
from experiments.temporal.common import (ERA_ORDER, POST_2017, REPO, SOURCES, bar_figure, boot_stat, era_label,
                                         fmt, md_table, write_json, write_md)
from experiments.temporal.title_match import normalize

PROMPTS = REPO / "experiments" / "temporal" / "trend_prompts.yaml"
TOP, SIM_TOP, FETCH = 50, 10, 400


def trend_pairs() -> list[tuple[str, str]]:
    return [tuple(p) for p in yaml.safe_load(PROMPTS.read_text())]


def title_frequency(terms, titles, modified_at) -> dict:
    """{term: {substring, token, per_million, years}} over normalised train titles."""
    norm = [normalize(t) for t in titles]
    years = [datetime.fromtimestamp(int(s), timezone.utc).year for s in modified_at]
    out = {}
    for term in terms:
        t = normalize(term)
        sub = [i for i, x in enumerate(norm) if t in x]
        tok = [i for i in sub if f" {t} " in f" {norm[i]} "]
        out[term] = {"substring": len(sub), "token": len(tok), "per_million": 1e6 * len(sub) / len(norm),
                     "years": dict(sorted(Counter(years[i] for i in sub).items()))}
    return out


def top_keys(scores_rows, store, k=TOP):
    """First k distinct recording keys (and their scores) from a ranked row list."""
    scores, rows = scores_rows
    seen, keys, sims = set(), [], []
    for s, r in zip(scores, rows):
        r = int(r)
        if r < 0 or store.keys[r] in seen:
            continue
        seen.add(store.keys[r])
        keys.append(store.keys[r])
        sims.append(float(s))
        if len(keys) == k:
            break
    return keys, sims


def describe(keys, sims, maps) -> dict:
    out = {"top10_sim": float(np.mean(sims[:SIM_TOP]))}
    for s in SOURCES:
        eras = [era_label(maps[s], k) for k in keys]
        known = [e for e in eras if e != "unknown"]
        out[s] = {"era_counts": {e: eras.count(e) for e in ERA_ORDER if e in eras},
                  "post2017_share": sum(e in POST_2017 for e in eras) / len(eras),
                  "post2017_share_known": sum(e in POST_2017 for e in known) / len(known) if known else None}
    return out


def retrieve(sh, texts) -> dict[str, tuple[list, list]]:
    store = sh.store("full+pool")
    with gpu_slot("infer", label="temporal-word_usage"):
        q = np.asarray(sh.encoder()(list(texts)), dtype="float32")
        scores, rows = make_ranker(store.vectors).search(q, FETCH)
    scores, rows = np.asarray(scores), np.asarray(rows)
    return {t: top_keys((scores[i], rows[i]), store) for i, t in enumerate(texts)}


def paired(pairs, res, metric) -> dict:
    diffs, ids = [], []
    for i, (t, p) in enumerate(pairs):
        a, b = metric(res[t]), metric(res[p])
        if a is not None and b is not None:
            diffs.append(a - b)
            ids.append(i)
    return boot_stat(diffs, ids)


def run(sh) -> dict:
    pairs = trend_pairs()
    tm = load_train_matrix(sh.store("full").ids)
    freq = title_frequency([t for t, _ in pairs], tm.titles, tm.modified_at)
    texts = [x for pair in pairs for x in pair]
    found = retrieve(sh, texts)
    res = {t: describe(*found[t], sh.maps) for t in texts}
    for t, p in pairs:
        a, b = set(found[t][0]), set(found[p][0])
        res[t]["jaccard_vs_paraphrase"] = len(a & b) / len(a | b)
    comp = {"top10_sim": paired(pairs, res, lambda r: r["top10_sim"]),
            **{f"post2017_share_{s}": paired(pairs, res, lambda r, s=s: r[s]["post2017_share"]) for s in SOURCES},
            **{f"post2017_share_known_{s}": paired(pairs, res, lambda r, s=s: r[s]["post2017_share_known"])
               for s in SOURCES}}
    jac = boot_stat([res[t]["jaccard_vs_paraphrase"] for t, _ in pairs], list(range(len(pairs))))
    zero = [t for t, _ in pairs if freq[t]["substring"] == 0]
    out = {"n_train_titles": len(tm.titles), "title_frequency": freq, "retrieval": res,
           "paired_trend_minus_paraphrase": comp, "jaccard_mean": jac, "terms_absent_from_titles": zero}
    write_json("word_usage", out)
    rows = [[t, freq[t]["substring"], freq[t]["token"], f"{res[t]['top10_sim']:.3f}", f"{res[p]['top10_sim']:.3f}",
             f"{res[t]['isrc']['post2017_share']:.2f} / {res[p]['isrc']['post2017_share']:.2f}",
             f"{res[t]['deezer']['post2017_share']:.2f} / {res[p]['deezer']['post2017_share']:.2f}",
             f"{res[t]['jaccard_vs_paraphrase']:.2f}"] for t, p in pairs]
    md = ["# Word usage: post-2017 music terms in MPD titles and CLAP text retrieval (full+pool)", "",
          f"Train titles: {len(tm.titles):,}. Title counts are normalised substring / whole-token matches. "
          "Post-2017 share = share of the top 50 distinct recordings labelled 2018+ (trend / paraphrase).", "",
          md_table(["term", "titles (substr)", "titles (token)", "top-10 sim term", "top-10 sim paraphrase",
                    "post-2017 isrc", "post-2017 deezer", "Jaccard top-50"], rows), "",
          "## Paired trend - paraphrase (bootstrap over the 20 pairs)", "",
          md_table(["metric", "mean diff [95% CI]"], [[k, fmt(v)] for k, v in comp.items()]
                   + [["Jaccard(trend, paraphrase) mean", fmt(jac)]])]
    write_md("word_usage", "\n".join(md))
    series = {}
    for s in SOURCES:
        for kind, idx in (("term", 0), ("paraphrase", 1)):
            vals = [res[p[idx]][s]["post2017_share"] for p in pairs]
            series[f"{kind} ({s})"] = {"post-2017 share": boot_stat(vals, list(range(len(pairs))))}
    bar_figure("word_usage_post2017", series, "Post-2017 share of CLAP top-50 (full+pool)", "share",
               cats=["post-2017 share"])
    figs = {"word_usage_post2017": "Mean share of post-2017 recordings in the CLAP text top 50 on full+pool for the "
                                   "20 trend terms vs their pre-2017 paraphrases, per era source, 95% bootstrap CIs "
                                   "over prompts."}
    answer = (f"{len(zero)}/20 trend terms never occur in the {len(tm.titles):,} MPD training titles; "
              f"trend - paraphrase top-10 similarity {fmt(comp['top10_sim'])}, post-2017 share of top 50 "
              f"(isrc) {fmt(comp['post2017_share_isrc'])}, mean Jaccard of top 50 {fmt(jac, 2)}.")
    return {"answer": answer, "figures": figs}
