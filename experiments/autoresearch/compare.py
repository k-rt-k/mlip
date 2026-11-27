"""Paired comparison of two runs on the same examples, plus the merge rule.

CLI: python -m experiments.autoresearch.compare <run_a> <run_b> [--n-boot 1000] [--title-buckets 0,1]
run_a is the current best, run_b the candidate; every delta is b - a with a paired group-bootstrap
95% CI (playlist groups), overall and per n_seeds slice. Refuses (exit message) when the runs differ
in split, catalog, mode, split_hash or catalog_hash, or either is dirty. Exit 0 = MERGE, 1 = NO-MERGE.
--title-buckets restricts both runs to examples whose prompt title hashes into those buckets.

Merge rule (identical in docs/AUTORESEARCH.md): MERGE iff
  1. the overall paired-bootstrap 95% CI lower bound of delta precision@5 (b - a) is > 0, and
  2. b's overall pop_median@5 is at most 20% below a's: (b - a) / a >= -0.20 (no check when a <= 0).
"""
import argparse
import copy
import json
import sys

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
from evaluation.scoring import aggregate, paired_delta
from experiments.autoresearch.title_buckets import in_buckets, parse_buckets

METRICS = ("precision@5", "hit_rate@5", "ndcg@5", "recall@50")
PRIMARY = "precision@5"
POP = "pop_median@5"
POP_MAX_DROP = 0.20
SAME_CONFIG = ("split", "catalog", "mode")
SAME_HASH = ("split_hash", "catalog_hash")


class Incomparable(ValueError):
    """The two runs are not a valid paired comparison."""


def load_run(run_id, root=None) -> dict:
    d = (root or data_path("autoresearch", "runs")) / run_id
    run = {name: json.loads((d / f"{name}.json").read_text())
           for name in ("config", "provenance", "metrics", "per_example")}
    return {"run_id": run_id, **run}


def check_comparable(a: dict, b: dict) -> None:
    bad = [f"{k}: {a['config'][k]} != {b['config'][k]}" for k in SAME_CONFIG if a["config"][k] != b["config"][k]]
    for k in SAME_HASH:
        ha, hb = a["metrics"].get(k), b["metrics"].get(k)
        if ha is None or hb is None or ha != hb:
            bad.append(f"{k}: {ha} != {hb}")
    for r in (a, b):
        if r["provenance"].get("dirty") or r["metrics"].get("dirty"):
            bad.append(f"{r['run_id']} is dirty")
    if bad:
        raise Incomparable("; ".join(bad))


def _slices(per_ex) -> list:
    return [None] + sorted({v["n_seeds"] for v in per_ex.values() if v.get("n_seeds") is not None})


def _pop(run):
    return run["metrics"]["aggregate"]["overall"].get(POP, {}).get("mean")


def merge_decision(primary: dict, pop_a, pop_b) -> tuple[bool, list[str]]:
    """The merge rule above; returns (merge, reasons for NO-MERGE)."""
    reasons = []
    if primary["lo"] is None or not primary["lo"] > 0:
        reasons.append(f"{PRIMARY} delta CI lower bound {primary['lo']} is not > 0")
    if pop_a is not None and pop_a > 0:
        rel = None if pop_b is None else (pop_b - pop_a) / pop_a
        if rel is None or rel < -POP_MAX_DROP:
            reasons.append(f"{POP} regressed beyond -{POP_MAX_DROP:.0%}: {pop_a} -> {pop_b}"
                           + ("" if rel is None else f" ({rel:+.1%})"))
    return not reasons, reasons


def compare(a: dict, b: dict, *, n_boot=1000, seed=0) -> dict:
    check_comparable(a, b)
    deltas = {}
    for n in _slices(a["per_example"]):
        name = "overall" if n is None else f"n_seeds={n}"
        deltas[name] = {m: paired_delta(b["per_example"], a["per_example"], m, n_boot=n_boot, seed=seed,
                                        group_key="group", n_seeds=n) for m in METRICS}
    pop_a, pop_b = _pop(a), _pop(b)
    merge, reasons = merge_decision(deltas["overall"][PRIMARY], pop_a, pop_b)
    return {"a": a["run_id"], "b": b["run_id"], "deltas": deltas, "pop_median": (pop_a, pop_b),
            "merge": merge, "reasons": reasons}


def render(res: dict) -> str:
    fmt = lambda x: "na" if x is None else f"{x:+.4f}"
    lines = [f"a (current best): {res['a']}", f"b (candidate):    {res['b']}", "delta = b - a, 95% paired CI", ""]
    for name, ms in res["deltas"].items():
        lines.append(f"[{name}] " + "  ".join(f"{m}={fmt(d['delta'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"
                                              for m, d in ms.items()))
    pa, pb = res["pop_median"]
    lines += [f"{POP}: a={pa} b={pb}", ""]
    lines.append("MERGE" if res["merge"] else "NO-MERGE: " + "; ".join(res["reasons"]))
    return "\n".join(lines)


def _split_path(split: str):
    return data_path("splits", "v1", f"{split}.jsonl")


def split_titles(split: str) -> dict:
    """{example_id: title} for a split file: `meta.titles` (tuple, multi-playlist examples) when present,
    else `meta.title` (free-text splits keep the source playlist title there), else the prompt;
    examples with a null prompt are omitted."""
    path = _split_path(split)
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    def title(r):
        meta = r.get("meta") or {}
        return tuple(meta["titles"]) if meta.get("titles") else meta.get("title") or r["prompt"]
    return {r["example_id"]: title(r) for r in rows if r.get("prompt") is not None}


def _in(title, buckets) -> bool:
    """A title tuple (multi-playlist example) is in the slice only when every title is."""
    return all(in_buckets(t, buckets) for t in ((title,) if isinstance(title, str) else title))


def slice_runs(a: dict, b: dict, buckets, titles: dict, n_boot=1000) -> tuple:
    """Copies of a and b keeping only examples whose title(s) are all in buckets; metrics.aggregate recomputed on the slice."""
    out = []
    for run in (a, b):
        r = copy.deepcopy(run)
        r["per_example"] = {e: v for e, v in run["per_example"].items()
                            if e in titles and _in(titles[e], buckets)}
        r["metrics"]["aggregate"] = (aggregate(r["per_example"], n_boot=n_boot, group_key="group")
                                     if r["per_example"] else {"overall": {POP: {"mean": None}}})
        out.append(r)
    return out[0], out[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--title-buckets", type=parse_buckets, default=None, help="e.g. 0,1")
    a = ap.parse_args(argv)
    try:
        ra, rb = load_run(a.run_a), load_run(a.run_b)
        if a.title_buckets is not None:
            check_comparable(ra, rb)
            split = ra["config"]["split"]
            if file_hash(_split_path(split)) != ra["metrics"]["split_hash"]:
                raise Incomparable(f"split file {split} changed since the runs (split_hash mismatch)")
            ra, rb = slice_runs(ra, rb, a.title_buckets, split_titles(split), n_boot=a.n_boot)
            kept = ra["per_example"]
            print(f"slice: title buckets {{{', '.join(map(str, sorted(a.title_buckets)))}}}: "
                  f"{len({v['group'] for v in kept.values()})} playlists, {len(kept)} examples kept")
        res = compare(ra, rb, n_boot=a.n_boot)
    except Incomparable as err:
        sys.exit(f"compare refused: {err}")
    print(render(res))
    return 0 if res["merge"] else 1


if __name__ == "__main__":
    sys.exit(main())
