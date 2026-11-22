"""Score mpd-dev prompt runs on the unseen-title subset: dev examples whose normalised title
(`title.normalize`) has no exact match among train-playlist titles (`load_train_matrix`).

Analysis only (reads the dev split for titles and run per_example files; never imported by methods).
CLI: python -m experiments.autoresearch.unseen_titles <baseline_run> <run> [<run> ...]
Prints n, per-run means with group-bootstrap CIs, and paired deltas (run - baseline).
"""
import argparse

from evaluation.catalog_store import load_catalog
from evaluation.examples import for_mode, load_examples
from evaluation.run import split_path
from evaluation.scoring import aggregate, paired_delta
from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.compare import METRICS, load_run
from experiments.autoresearch.methods.title import normalize


def unseen_ids(split="mpd-dev") -> set[str]:
    """Example ids of `split` prompt examples whose normalised title is absent from train titles."""
    train = {normalize(t) for t in load_train_matrix(load_catalog("full").ids).titles}
    return {e.example_id for e in for_mode(load_examples(split_path(split)), "prompt")
            if normalize(e.prompt) not in train}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    ids = unseen_ids()
    base = {i: v for i, v in load_run(a.baseline)["per_example"].items() if i in ids}
    groups = {v["group"] for v in base.values()}
    print(f"unseen-title subset: {len(base)} examples, {len(groups)} playlists")
    fmt = lambda d: f"{d['mean']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"
    for r in [a.baseline] + a.runs:
        pe = {i: v for i, v in load_run(r)["per_example"].items() if i in ids}
        o = aggregate(pe, group_key="group")["overall"]
        line = f"{r}  " + "  ".join(f"{m}={fmt(o[m])}" for m in METRICS + ("pop_median@5",))
        if r != a.baseline:
            d = paired_delta(pe, base, "precision@5", group_key="group")
            line += f"  dP@5={d['delta']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        print(line)


if __name__ == "__main__":
    main()
