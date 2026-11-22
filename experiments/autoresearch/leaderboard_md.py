"""Regenerate results/autoresearch/leaderboard.md from leaderboard.jsonl.

CLI: python -m experiments.autoresearch.leaderboard_md [--out results/autoresearch/leaderboard.md]
Shows the best row per (mode, split, catalog) by precision@5 (reruns excluded), CIs as mean [lo, hi].
"""
import argparse
from pathlib import Path

from autoresearch import leaderboard

PRIMARY = "precision@5"
COLUMNS = (PRIMARY, "hit_rate@5", "ndcg@5", "recall@50", "pop_median@5", "pop_p10@5",
           "obscure_share@5", "artist_unique@5")


def _fmt(v) -> str:
    return "na" if not v or v["mean"] is None else f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"


def best_rows(rows):
    best = {}
    for r in rows:
        if r["name"].startswith("rerun:"):
            continue
        key = (r["mode"], r["split"], r["catalog"])
        score = r["metrics"]["overall"][PRIMARY]["mean"] or 0.0
        if key not in best or score > best[key][0]:
            best[key] = (score, r)
    return [best[k][1] for k in sorted(best)]


def render(rows) -> str:
    head = ["mode", "split", "catalog", "name", *COLUMNS, "test"]
    lines = ["# Autoresearch leaderboard", "",
             "Generated from `leaderboard.jsonl`; best row per (mode, split, catalog) by precision@5. "
             "Do not edit by hand.", "",
             f"Test touches logged: {sum(1 for r in rows if r['test_touch'])}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in best_rows(rows):
        o = r["metrics"]["overall"]
        cells = [r["mode"], r["split"], r["catalog"], r["name"], *(_fmt(o.get(c)) for c in COLUMNS),
                 "yes" if r["test_touch"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/autoresearch/leaderboard.md")
    out = Path(ap.parse_args(argv).out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(leaderboard.read()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
