"""Q1a catalog gap: per release era, the share of YTM songs whose recording key is in the full MPD catalog.

Sets: hidden songs of ytm-test seed examples (unique per source playlist, CI over source playlists),
reference songs of ytm-test prompt examples (unique per prompt, CI over prompts), and every ytm-test song
(seed, hidden, reference; unique keys, CI over songs). Both era sources are reported.
"""
from experiments.temporal.common import (SOURCES, POST_2017, bar_figure, by_era, boot_stat, era_label,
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


def run(sh) -> dict:
    examples = load_split("ytm-test")
    full = sh.store("full")
    sets = song_sets(examples, sh.maps, set(full.keys))
    out = {"sets": {}, "overall": {}, "agreement": {}}
    for name, recs in sets.items():
        out["overall"][name] = boot_stat([r["in_catalog"] for r in recs], [r["group"] for r in recs])
        out["agreement"][name] = agreement(recs)
        out["sets"][name] = {s: by_era(recs, "in_catalog", s) for s in SOURCES}
        for s in SOURCES:   # post-2017 songs pooled, the headline contrast
            new = [r for r in recs if r[SOURCES[s]] in POST_2017]
            out["sets"][name][s]["post-2017"] = boot_stat([r["in_catalog"] for r in new], [r["group"] for r in new])
    write_json("catalog_gap", out)
    md = ["# Catalog gap: share of YTM songs present in the full MPD catalog, by release era", "",
          "95% CI: group bootstrap (hidden: source playlists; reference: prompts; all_songs: songs).", ""]
    for name in sets:
        md += [f"## {name}: overall {fmt(out['overall'][name])} (n={out['overall'][name]['n']}); "
               f"ISRC/Deezer era agreement {out['agreement'][name]['era_agreement'] or 0:.2f} "
               f"on {out['agreement'][name]['n_both']} songs with both", "",
               era_table({f"{s} era": out["sets"][name][s] for s in SOURCES}, "in-catalog share"), ""]
    figs = {}
    for s in SOURCES:
        f = f"catalog_gap_{s}"
        bar_figure(f, {n: out["sets"][n][s] for n in sets}, f"Share of YTM songs in the MPD catalog ({s} era)",
                   "share in catalog")
        figs[f] = (f"Share of ytm-test songs whose recording is in the 1.03M-song MPD catalog, by {s} release "
                   "era, with 95% group-bootstrap CIs.")
    write_md("catalog_gap", "\n".join(md))
    h = out["sets"]["hidden"]
    old = {s: h[s].get("<=2009") for s in SOURCES}
    new = {s: h[s].get("post-2017") for s in SOURCES}
    answer = ("Hidden songs released after 2017 are in the catalog at "
              + ", ".join(f"{fmt(new[s], 2)} ({s})" for s in SOURCES) + " vs "
              + ", ".join(f"{fmt(old[s], 2)} ({s})" for s in SOURCES) + " for <=2009 songs.")
    return {"answer": answer, "figures": figs, "overall": out["overall"]}
