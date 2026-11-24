"""Regenerate results/autoresearch/leaderboard.md from leaderboard.jsonl.

CLI: python -m experiments.autoresearch.leaderboard_md [--out results/autoresearch/leaderboard.md]
Development splits: the best row per (mode, split, catalog) by precision@5. Held-out splits (mpd-test,
ytm-test): no best selection; every `final-*` name once (its latest row). CIs as mean [lo, hi]. Excluded:
reruns, dirty rows, and stale rows whose split_hash or catalog_hash differs from the current files (rows
without a catalog_hash are stale). `full+pool` rows are marked answer-enriched (the pool holds only YTM
eval songs, so they are an upper bound). Test touches = distinct run ids in test_touches.jsonl or rows.
"""
import argparse
import warnings
from functools import cache
from pathlib import Path

from autoresearch import leaderboard
from autoresearch.provenance import file_hash
from evaluation.catalog_store import catalog_hash

PRIMARY = "precision@5"
HELD_OUT = ("mpd-test", "ytm-test")   # as evaluation.run.HELD_OUT (not imported: keeps this light)
POOL_NOTE = ("`full+pool (answer-enriched catalog)`: the added pool holds only YTM eval songs (seeds, "
             "hidden songs, references), so these numbers are an upper bound on what adding missing "
             "songs recovers; pool rows are also distinguishable (popularity 0, empty artist).")
COLUMNS = (PRIMARY, "hit_rate@5", "ndcg@5", "recall@50", "pop_median@5", "pop_p10@5",
           "obscure_share@5", "artist_unique@5")


@cache
def current_hashes(split, catalog):
    """(split_hash, catalog_hash) of the files as they are now (None when absent)."""
    from evaluation.run import split_path
    p = split_path(split)
    try:
        cat = catalog_hash(catalog)
    except ValueError:
        cat = None
    return (file_hash(p) if p.exists() else None), cat


def _fmt(v) -> str:
    return "na" if not v or v["mean"] is None else f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"


def _is_current(r, current) -> bool:
    split_h, cat_h = current(r["split"], r["catalog"])
    return r.get("catalog_hash") is not None and r.get("split_hash") == split_h and r["catalog_hash"] == cat_h


def final_rows(rows):
    """Held-out `final-*` rows, one per name (the latest), sorted by (mode, split, catalog, name)."""
    last = {r["name"]: r for r in rows if r["split"] in HELD_OUT and r["name"].startswith("final-")}
    return sorted(last.values(), key=lambda r: (r["mode"], r["split"], r["catalog"], r["name"]))


def best_rows(rows):
    """Best row per (mode, split, catalog) by precision@5, development splits only."""
    rows = [r for r in rows if r["split"] not in HELD_OUT]
    best = {}
    for r in rows:
        key = (r["mode"], r["split"], r["catalog"])
        score = r["metrics"]["overall"][PRIMARY]["mean"] or 0.0
        if key not in best or score > best[key][0]:
            best[key] = (score, r)
    return [best[k][1] for k in sorted(best)]


def _table(rows):
    head = ["mode", "split", "catalog", "name", *COLUMNS, "test"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        o = r["metrics"]["overall"]
        cat = "full+pool (answer-enriched catalog)" if r["catalog"] == "full+pool" else r["catalog"]
        cells = [r["mode"], r["split"], cat, r["name"], *(_fmt(o.get(c)) for c in COLUMNS),
                 "yes" if r["test_touch"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(rows, touches=(), current=current_hashes) -> str:
    rows = [r for r in rows if not r["name"].startswith("rerun:")]
    dirty = [r for r in rows if r.get("dirty")]
    clean = [r for r in rows if not r.get("dirty")]
    fresh = [r for r in clean if _is_current(r, current)]
    for cat in sorted({r["catalog"] for r in clean if current(r["split"], r["catalog"])[1] is None}):
        warnings.warn(f"catalog_hash({cat!r}) is None: its rows are marked stale (missing catalog input files?)")
    n_touch = len({t.get("run_id") or f"{t.get('name')}@{t.get('time')}" for t in touches}
                  | {r["run_id"] for r in rows if r["test_touch"]})
    return "\n".join([
        "# Autoresearch leaderboard", "",
        "Generated from `leaderboard.jsonl` from clean rows whose split and catalog hashes match the current "
        "files. Do not edit by hand.", "",
        f"Test touches logged: {n_touch}", "",
        f"Dirty rows excluded: {len(dirty)}. Stale rows excluded (split/catalog hash): {len(clean) - len(fresh)}.", "",
        "## Best on development splits", "",
        "Best row per (mode, split, catalog) by precision@5; selection uses development splits only.", "",
        *_table(best_rows(fresh)), "",
        "## Final held-out evaluation", "",
        f"Every `final-*` config on {' / '.join(HELD_OUT)}, its latest clean row; configs were frozen on "
        "development results, and no best row is selected here.", "",
        *_table(final_rows(fresh)), "",
        POOL_NOTE]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/autoresearch/leaderboard.md")
    out = Path(ap.parse_args(argv).out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(leaderboard.read(), leaderboard.read_test_touches()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
