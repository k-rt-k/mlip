"""Score mpd-dev prompt runs on title subsets. Default: dev examples whose normalised title
(`title.normalize`) appears in at most `--max-count` train playlists (`load_train_matrix`; 0 = unseen).
`--adapter-sample N`: instead, titles absent from train_adapter's seeded N-playlist sample (seed 0).

Analysis only (reads the dev split for titles and run per_example files; never imported by methods).
CLI: python -m experiments.autoresearch.unseen_titles [--max-count K | --adapter-sample N] <baseline> <run> ...
Prints n, per-run means with group-bootstrap CIs, and paired deltas (run - baseline).
"""
import argparse
from collections import Counter

from evaluation.catalog_store import load_catalog
from evaluation.examples import for_mode, load_examples
from evaluation.run import split_path
from evaluation.scoring import aggregate, paired_delta
from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.compare import METRICS, load_run
from experiments.autoresearch.methods.title import normalize


def subset_ids(max_count=0, adapter_sample=None, split="mpd-dev") -> set[str]:
    """Example ids of `split` prompt examples whose normalised title is rare in train (<= max_count
    playlists), or, with `adapter_sample`, absent from the adapter's training titles."""
    store = load_catalog("full")
    tm = load_train_matrix(store.ids)
    if adapter_sample:
        from experiments.autoresearch.train_adapter import title_pairs
        known = set(title_pairs(tm, store.vectors, adapter_sample, 0)[0])
        keep = lambda n: n not in known
    else:
        count = Counter(normalize(t) for t in tm.titles)
        keep = lambda n: count.get(n, 0) <= max_count
    return {e.example_id for e in for_mode(load_examples(split_path(split)), "prompt") if keep(normalize(e.prompt))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-count", type=int, default=0)
    ap.add_argument("--adapter-sample", type=int, default=None)
    ap.add_argument("baseline")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    ids = subset_ids(a.max_count, a.adapter_sample)
    base = {i: v for i, v in load_run(a.baseline)["per_example"].items() if i in ids}
    groups = {v["group"] for v in base.values()}
    print(f"subset (max_count={a.max_count}, adapter_sample={a.adapter_sample}): {len(base)} examples, {len(groups)} playlists")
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
