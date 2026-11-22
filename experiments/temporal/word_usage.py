"""Q3 word usage: do post-2017 music terms exist in the MPD vocabulary, and how does CLAP handle them?

(a) Train-title document frequency of each frozen trend term (normalised substring match, plus a
    whole-token variant) in MPD training playlists, with the modified_at years of the matches.
(b) CLAP text retrieval on `full+pool` for each term and its pre-2017 paraphrase: mean top-10 similarity,
    Jaccard of the two top-50 key sets, era mix of the top 50 (both sources) and the post-2017 share among the
    top-50 POOL rows (MPD rows are all pre-Nov-2017 recordings, so their 2018+ ISRC labels are registration
    noise; the catalog base rate is reported). Trend - paraphrase differences are compared with the same
    differences for 10 pre-2017 control genres (`control_prompts.yaml`, frozen before scoring): a
    difference-in-differences with a bootstrap CI over pairs. Query form and length confound the raw gaps.
"""
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import yaml

from autoresearch.gpu_lock import gpu_slot
from evaluation.run_context import make_ranker
from evaluation.train_matrix import load_train_matrix
from experiments.temporal.common import (ERA_ORDER, POST_2017, REPO, SOURCES, bar_figure, boot_diff, boot_stat, era_label,
                                         fmt, md_table, write_json, write_md)
from experiments.autoresearch.methods.title import normalize

PROMPTS = REPO / "experiments" / "temporal" / "trend_prompts.yaml"
CONTROLS = REPO / "experiments" / "temporal" / "control_prompts.yaml"
MIN_KNOWN = 10
TOP, SIM_TOP, FETCH = 50, 10, 400


def trend_pairs(path=PROMPTS) -> list[tuple[str, str]]:
    return [tuple(p) for p in yaml.safe_load(path.read_text())]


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


def describe(keys, sims, maps, full_keys) -> dict:
    out = {"top10_sim": float(np.mean(sims[:SIM_TOP]))}
    pool = [k for k in keys if k not in full_keys]
    out["n_pool_rows"] = len(pool)
    for s in SOURCES:
        eras = [era_label(maps[s], k) for k in keys]
        known = [era_label(maps[s], k) for k in pool if era_label(maps[s], k) != "unknown"]
        out[s] = {"era_counts": {e: eras.count(e) for e in ERA_ORDER if e in eras}, "n_pool_known": len(known),
                  "post2017_share_pool_known": (sum(e in POST_2017 for e in known) / len(known)
                                                if len(known) >= MIN_KNOWN else None)}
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


def _diffs(pairs, res, metric):
    return [metric(res[t]) - metric(res[p]) if metric(res[t]) is not None and metric(res[p]) is not None else None
            for t, p in pairs]


def did(trend, control, res, metric) -> dict:
    """trend-pair mean (term - paraphrase) minus control-pair mean, bootstrap over pairs; plus each side."""
    a, b = _diffs(trend, res, metric), _diffs(control, res, metric)
    vals = [x for x in a + b if x is not None]
    groups = [f"t{i}" for i, x in enumerate(a) if x is not None] + [f"c{i}" for i, x in enumerate(b) if x is not None]
    in_a = [g.startswith("t") for g in groups]
    side = lambda xs, tag: boot_stat([x for x in xs if x is not None], [f"{tag}{i}" for i, x in enumerate(xs) if x is not None])
    return {"trend": side(a, "t"), "control": side(b, "c"),
            "trend_minus_control": boot_diff(vals, groups, in_a, [not x for x in in_a])}


def run(sh) -> dict:
    pairs, controls = trend_pairs(), trend_pairs(CONTROLS)
    tm = load_train_matrix(sh.store("full").ids)
    freq = title_frequency([t for t, _ in pairs + controls], tm.titles, tm.modified_at)
    texts = [x for pair in pairs + controls for x in pair]
    found = retrieve(sh, texts)
    full_keys = set(sh.store("full").keys)
    res = {t: describe(*found[t], sh.maps, full_keys) for t in texts}
    for t, p in pairs + controls:
        a, b = set(found[t][0]), set(found[p][0])
        res[t]["jaccard_vs_paraphrase"] = res[p]["jaccard_vs_paraphrase"] = len(a & b) / len(a | b)
    comp = {"top10_sim": did(pairs, controls, res, lambda r: r["top10_sim"]),
            **{f"post2017_share_pool_{s}": did(pairs, controls, res, lambda r, s=s: r[s]["post2017_share_pool_known"])
               for s in SOURCES}}
    jac = {kind: boot_stat([res[t]["jaccard_vs_paraphrase"] for t, _ in ps], list(range(len(ps))))
           for kind, ps in (("trend", pairs), ("control", controls))}
    jac["trend_minus_control"] = boot_diff([res[t]["jaccard_vs_paraphrase"] for t, _ in pairs + controls],
                                           [f"p{i}" for i in range(len(pairs) + len(controls))],
                                           [True] * len(pairs) + [False] * len(controls),
                                           [False] * len(pairs) + [True] * len(controls))
    cat_isrc = [era_label(sh.maps["isrc"], k) for k in set(full_keys)]
    base = sum(e in POST_2017 for e in cat_isrc) / len(cat_isrc)
    zero = [t for t, _ in pairs if freq[t]["substring"] == 0]
    tm_p5 = {n: sh.harness(n, *spec)[0] for n, spec in _prompt_runs().items()}
    p5 = {n: boot_stat([v["precision@5"] for v in pe.values()], [v["group"] for v in pe.values()]) for n, pe in tm_p5.items()}
    out = {"n_train_titles": len(tm.titles), "title_frequency": freq, "retrieval": res, "trend_vs_control": comp,
           "jaccard": jac, "terms_absent_from_titles": zero, "catalog_isrc_post2017_base_rate": base,
           "mpd_dev_prompt_p5": p5}
    write_json("word_usage", out)
    row = lambda t, p, kind: [kind, t, freq[t]["substring"], freq[t]["token"], f"{res[t]['top10_sim']:.3f}",
                              f"{res[p]['top10_sim']:.3f}", f"{res[t]['jaccard_vs_paraphrase']:.2f}",
                              f"{res[t]['n_pool_rows']} / {res[p]['n_pool_rows']}"]
    md = ["# Word usage: post-2017 music terms in MPD titles and CLAP text retrieval (full+pool)", "",
          f"Train titles: {len(tm.titles):,}. Title counts are normalised substring / whole-token matches. Controls are "
          "pre-2017 genre terms frozen before scoring. Pool rows = top-50 recordings not in MPD (term / paraphrase).", "",
          md_table(["set", "term", "titles (substr)", "titles (token)", "top-10 sim term", "top-10 sim paraphrase",
                    "Jaccard top-50", "pool rows in top 50"],
                   [row(t, p, "trend") for t, p in pairs] + [row(t, p, "control") for t, p in controls]), "",
          "## Term - paraphrase differences: trend vs control (bootstrap over pairs)", "",
          md_table(["metric", "trend pairs", "control pairs", "trend minus control"],
                   [[k, fmt(v["trend"]), fmt(v["control"]), fmt(v["trend_minus_control"])] for k, v in comp.items()]
                   + [["Jaccard(term, paraphrase) (level, not a difference)", fmt(jac["trend"]), fmt(jac["control"]),
                       fmt(jac["trend_minus_control"])]]), "",
          f"Post-2017 share among pool rows is computed only when >= {MIN_KNOWN} pool rows carry that era label "
          f"(else '-'). Catalog base rate of ISRC-2018+ labels on MPD rows (registration noise): {base:.3f}.", "",
          "## mpd-dev prompt mode (title signal vs CLAP text)", "",
          md_table(["method", "P@5"], [[n, fmt(v, 4)] for n, v in p5.items()])]
    write_md("word_usage", "\n".join(md))
    series = {kind: {"top-10 sim diff": comp["top10_sim"][kind], "Jaccard": jac[kind]} for kind in ("trend", "control")}
    bar_figure("word_usage_trend_vs_control", series, "CLAP text: term minus paraphrase, trend vs control genres",
               "value", cats=["top-10 sim diff", "Jaccard"])
    figs = {"word_usage_trend_vs_control": "Term-minus-paraphrase CLAP top-10 similarity and term/paraphrase top-50 "
                                           "Jaccard for the 20 post-2017 trend terms vs 10 pre-2017 control genres "
                                           "(full+pool), 95% bootstrap CIs over pairs."}
    c = [t for t, _ in controls if freq[t]["substring"] > 0]
    d = comp["top10_sim"]["trend_minus_control"]
    if d["hi"] < 0:
        clap = ("CLAP text embeddings of post-2017 terms match catalog audio less strongly than old genre names do, "
                f"beyond the paraphrase gap (difference-in-differences of top-10 similarity {fmt(d)})")
    else:
        clap = ("CLAP text embeddings of post-2017 terms do not match catalog audio detectably less strongly than old "
                f"genre names, beyond the paraphrase gap (difference-in-differences {fmt(d)})")
    answer = (f"Post-2017 vocabulary is absent from MPD titles ({len(zero)}/20 trend terms in 0 of {len(tm.titles):,} "
              f"titles, against {len(c)}/{len(controls)} control genres present), so title-based signals cannot cover it; "
              f"title_match reaches mpd-dev prompt P@5 {fmt(p5['title_match'], 3)} vs clap_text "
              f"{fmt(p5['clap_text'], 4)}. {clap}. This is a similarity measure without relevance labels; the "
              f"{len(controls)} controls were chosen after the trend results were seen (frozen before they were scored), "
              "and n=10 is small.")
    return {"answer": answer, "figures": figs}


def _prompt_runs() -> dict:
    from experiments.temporal.mpd_years import RUNS
    return {n: RUNS[n] for n in ("title_match", "clap_text")}
