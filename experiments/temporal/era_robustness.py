"""Robustness of in-window era odds ratios (mpd-dev) to the popularity model and to the labelled subset.

For each era source the 2014-17 / 2010-13 vs <=2009 odds ratios of hit@50 are refitted with popularity
"none" (unadjusted), "linear", "decile" and "spline" (`regression.pop_features`), on (a) every song labelled
by that source and (b) the songs labelled by BOTH sources, where sample differences between the sources
vanish and only the label definition differs. The sources differ visibly in two ways: Deezer dates exist for
a 2% random subsample of catalog rows only, and ISRC 2014-17 includes older recordings re-registered later
(reissues / remasters), whose share is reported from the both-labels subset.
"""
from experiments.temporal.common import IN_WINDOW, SOURCES, by_era, fmt, md_table
from experiments.temporal.regression import logit

POP_MODELS = ("none", "linear", "decile", "spline")
ERA = "era=2014-17"


def reissue_share(recs) -> dict:
    """Among unique keys labelled by both sources with ISRC era 2014-17: share Deezer dates before 2014."""
    keys = {r["key"]: r for r in recs if r["era_isrc"] == "2014-17" and r["era_deezer"] != "unknown"}
    older = sum(r["era_deezer"] in ("<=2009", "2010-13") for r in keys.values())
    return {"n_keys": len(keys), "deezer_before_2014": older, "share": older / len(keys) if keys else None}


def robustness(recs, seeds_mode) -> dict:
    both = [r for r in recs if all(r[c] in IN_WINDOW for c in SOURCES.values())]
    out = {"reissue_share": reissue_share(recs), "fits": {}}
    for subset, rs in (("all labelled", recs), ("both labels", both)):
        for s, col in SOURCES.items():
            sub = [r for r in rs if r[col] in IN_WINDOW]
            entry = {"hit50": by_era(sub, "hit50", s, binary=True)}
            for pop in POP_MODELS:
                extra = {} if pop == "none" else {"log1p_occ": "log_occ"}
                if seeds_mode and pop != "none":
                    extra["seed_era_match"] = f"seed_match_{s}"
                lg = logit(sub, col, list(IN_WINDOW), extra, pop=pop)
                entry[pop] = {k: lg.get(k) for k in ("odds_ratio", "note", "n", "hits", "era_hits")}
            out["fits"][f"{subset} / {s}"] = entry
    return out


def verdict(rob) -> dict:
    """Direction of the 2014-17 odds ratio per fitted variant, and whether all adjusted variants agree."""
    dirs = {}
    for name, entry in rob["fits"].items():
        for pop in POP_MODELS:
            o = (entry[pop].get("odds_ratio") or {}).get(ERA)
            if o:
                dirs[f"{name} / {pop}"] = ("lower" if o["hi"] < 1 else "higher" if o["lo"] > 1 else "none", o["mean"])
    adjusted = {k: v[0] for k, v in dirs.items() if not k.endswith("/ none")}
    flexible = {k: v for k, v in dirs.items() if k.endswith(("/ decile", "/ spline"))}
    fdirs = {v[0] for v in flexible.values()}
    return {"directions": {k: v[0] for k, v in dirs.items()},
            "robust": len(set(adjusted.values())) == 1 and next(iter(adjusted.values()), "none") != "none",
            "flexible_direction": fdirs.pop() if len(fdirs) == 1 else "mixed",
            "flexible_or_range": [min(v[1] for v in flexible.values()), max(v[1] for v in flexible.values())]
            if flexible else None}


def md(rob, method) -> str:
    rows = []
    for name, entry in rob["fits"].items():
        h = entry["hit50"]
        rows.append([name, fmt(h.get("<=2009"), 4), fmt(h.get("2014-17"), 4)]
                    + [fmt((entry[p].get("odds_ratio") or {}).get(ERA), 2) or "-" if not entry[p].get("note")
                       else "not fitted" for p in POP_MODELS])
    r = rob["reissue_share"]
    return "\n".join([f"### Robustness of the 2014-17 vs <=2009 odds ratio: {method}", "",
                      md_table(["subset / era source", "hit@50 <=2009", "hit@50 2014-17"] + [f"OR, popularity {p}"
                               for p in POP_MODELS], rows), "",
                      f"ISRC-2014-17 recordings with a Deezer date before 2014 (both-labels subset, unique keys): "
                      f"{r['deezer_before_2014']}/{r['n_keys']}" + (f" ({r['share']:.0%})" if r["share"] is not None else ""),
                      ""])
