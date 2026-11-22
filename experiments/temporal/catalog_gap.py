"""Q1a catalog gap: per release era, the share of YTM songs whose recording key is in the full MPD catalog.

Sets: hidden songs of ytm-test seed examples (unique per source playlist, CI over source playlists),
reference songs of ytm-test prompt examples (unique per prompt, CI over prompts), and every ytm-test song
(seed, hidden, reference; unique keys, CI over songs). Both era sources are reported.

Label selection: every in-catalog song has an ISRC label, while absent songs are labelled only when Deezer
matched them, so per-era shares are conditional on a label ("labelled-only"). The "worst-case" share counts
every unlabelled song as belonging to that era (unlabelled songs are all absent): present / (n_era + n_unknown).
"""
from experiments.temporal.common import (ERA_ORDER, SOURCES, POST_2017, bar_figure, by_era, boot_stat, era_label,
                                         era_table, fmt, load_split, write_json, write_md)
from evaluation.scoring import group_of


def song_sets(examples, maps, present) -> dict[str, list[dict]]:
    """{set name: records(group, key, in_catalog, era_isrc, era_deezer)}, unique per (group, key)."""
    sets = {"hidden": {}, "reference": {}, "all_songs": {}}
    for e in examples:
        name = "reference" if e.example_id.startswith("ytm-prompt:") else "hidden"
        for k in set(e.hidden_keys) - set(e.seed_keys):
            sets[name].setdefault((group_of(e), k), None)
        for k in set(e.hidden_keys) | set(e.seed_keys):
            sets["all_songs"].setdefault((f"key:{k}", k), None)
    return {name: [{"group": g, "key": k, "in_catalog": float(k in present),
                    **{SOURCES[s]: era_label(maps[s], k) for s in SOURCES}} for g, k in sorted(d)]
            for name, d in sets.items()}


def agreement(records) -> dict:
    both = [r for r in records if "unknown" not in (r["era_isrc"], r["era_deezer"])]
    agree = sum(r["era_isrc"] == r["era_deezer"] for r in both)
    return {"n_both": len(both), "n": len(records), "era_agreement": agree / len(both) if both else None}


def worst_case(recs, s) -> dict:
    """{era: share present when all unlabelled songs are assigned to that era} (plus pooled post-2017)."""
    col, out = SOURCES[s], {}
    for name, eras in [(e, (e,)) for e in ERA_ORDER if e != "unknown"] + [("post-2017", POST_2017)]:
        sub = [r for r in recs if r[col] in eras or r[col] == "unknown"]
        if any(r[col] in eras for r in sub):
            out[name] = boot_stat([r["in_catalog"] for r in sub], [r["group"] for r in sub], binary=True)
    return out


def label_coverage(recs) -> dict:
    """Share of songs with an era label, split by in-catalog status (shows the label selection)."""
    out = {}
    for s, col in SOURCES.items():
        for flag, name in ((1.0, "in_catalog"), (0.0, "absent")):
            sub = [r for r in recs if r["in_catalog"] == flag]
            out[f"{s}:{name}"] = boot_stat([float(r[col] != "unknown") for r in sub], [r["group"] for r in sub],
                                           binary=True)
    return out


def run(sh) -> dict:
    examples = load_split("ytm-test")
    full = sh.store("full")
    sets = song_sets(examples, sh.maps, set(full.keys))
    out = {"sets": {}, "overall": {}, "agreement": {}}
    for name, recs in sets.items():
        out["overall"][name] = boot_stat([r["in_catalog"] for r in recs], [r["group"] for r in recs], binary=True)
        out["agreement"][name] = agreement(recs)
        out["label_coverage"] = out.get("label_coverage", {})
        out["label_coverage"][name] = label_coverage(recs)
        out["sets"][name] = {s: by_era(recs, "in_catalog", s, binary=True) for s in SOURCES}
        out.setdefault("worst_case", {})[name] = {s: worst_case(recs, s) for s in SOURCES}
        for s in SOURCES:   # post-2017 songs pooled, the headline contrast
            new = [r for r in recs if r[SOURCES[s]] in POST_2017]
            out["sets"][name][s]["post-2017"] = boot_stat([r["in_catalog"] for r in new], [r["group"] for r in new],
                                                          binary=True)
    write_json("catalog_gap", out)
    md = ["# Catalog gap: share of YTM songs present in the full MPD catalog, by release era", "",
          "95% CI: group bootstrap (hidden: source playlists; reference: prompts; all_songs: songs); `*` = "
          "Clopper-Pearson on the effective n (groups) for 0/n, n/n or n<30 cells. n = unique (group, song) pairs.",
          "Labelled-only = share among songs with that era label; worst-case = every unlabelled song (all absent "
          "from MPD) assigned to that era. In-catalog songs always carry an ISRC label, absent songs only when Deezer "
          "matched them, so labelled-only shares overstate coverage; the Deezer-era columns are the Deezer-matched "
          "songs, whose label does not depend on MPD membership.", ""]
    for name in sets:
        cov = out["label_coverage"][name]
        md += [f"## {name}: overall {fmt(out['overall'][name])}; "
               f"ISRC/Deezer era agreement {out['agreement'][name]['era_agreement'] or 0:.2f} "
               f"on {out['agreement'][name]['n_both']} songs with both", "",
               "Label coverage: " + "; ".join(f"{k} {fmt(v, 2)}" for k, v in cov.items()), ""]
        for s in SOURCES:
            md += [f"### {s} era", "", era_table({"labelled-only": out["sets"][name][s],
                                                 "worst-case": out["worst_case"][name][s]}, "in-catalog share"), ""]
    figs = {}
    for s in SOURCES:
        f = f"catalog_gap_{s}"
        bar_figure(f, {"hidden, labelled-only": out["sets"]["hidden"][s], "hidden, worst-case": out["worst_case"]["hidden"][s],
                       "reference, labelled-only": out["sets"]["reference"][s]},
                   f"Share of YTM songs in the MPD catalog ({s} era)", "share in catalog",
                   cats=[e for e in ERA_ORDER if e != "unknown"] + ["post-2017"])
        figs[f] = (f"Share of ytm-test hidden and reference songs whose recording is in the 1.03M-song MPD catalog, by "
                   f"{s} release era: among labelled songs and worst-case (unlabelled songs assigned to the era); 95% "
                   "group-bootstrap or exact CIs.")
    write_md("catalog_gap", "\n".join(md))
    h, w = out["sets"]["hidden"], out["worst_case"]["hidden"]
    pair = lambda s, e: f"{fmt(h[s].get(e), 2)} labelled-only, {fmt(w[s].get(e), 2)} worst-case"
    answer = ("Yes, newer songs are missing: among era-labelled ytm-test hidden songs, post-2017 songs are in the MPD "
              "catalog at " + "; ".join(f"{s} {pair(s, 'post-2017')}" for s in SOURCES) + ", against <=2009 songs at "
              + "; ".join(f"{s} {pair(s, '<=2009')}" for s in SOURCES) + f". Overall {fmt(out['overall']['hidden'], 2)}"
              " of hidden songs are in the catalog; Deezer post-2017 labels include some MPD songs (possibly "
              "reissue or compilation dates, unverified).")
    return {"answer": answer, "figures": figs, "overall": out["overall"]}
