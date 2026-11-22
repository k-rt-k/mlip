"""Score one method config end to end and log it to the leaderboard.

CLI: python -m evaluation.run --config experiments/autoresearch/configs/<x>.yaml [--allow-dirty] [--test]
Writes predictions.json, per_example.json, metrics.json and log.txt into the run directory and
appends one leaderboard row. `split: ytm-test` or `mpd-test` is refused unless --test is passed; the
touch is logged to autoresearch/test_touches.jsonl before the method runs. Config key
`sampling_seeds` (default 1) runs the method once per seed `seed + i`, reseeding numpy/torch/random.
`catalog: pool` (YTM clip pool) exists for the parity check only and is refused here.
"""
import argparse
import dataclasses
import importlib
import sys
import time
from pathlib import Path

import numpy as np

from autoresearch import leaderboard
from autoresearch.paths import data_path
from autoresearch.provenance import config_hash, file_hash, load_config, seed_everything, start_run
from evaluation.catalog_store import catalog_hash, load_catalog
from evaluation.examples import for_mode, load_examples, mask_inputs, opaque_id
from evaluation.run_context import RunContext
from evaluation.scoring import KS, META_FIELDS, aggregate, group_of, ranked_keys, score_example

HELD_OUT = ("ytm-test", "mpd-test")   # held-out splits: need --test, logged as test touches
N_BOOT = 1000


class RunRefused(PermissionError):
    """The config may not be scored by this harness (held-out split without --test, pool catalog)."""


def split_path(split):
    return data_path("splits", "v1", f"{split}.jsonl")


def is_test_split(path) -> bool:
    """True if `path` is a held-out split file: same resolved path (catches ../ and symlinks)
    or same content hash (catches copies)."""
    path = Path(path)
    for name in HELD_OUT:
        test = split_path(name)
        if path.resolve() == test.resolve():
            return True
        if test.exists() and path.exists() and file_hash(path) == file_hash(test):
            return True
    return False


def resolve_method(spec: str):
    """"package.module:function" -> callable."""
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"method must be 'module:function', got {spec!r}")
    return getattr(importlib.import_module(module), name)


def _check(preds, examples, n_rows):
    missing = [e.example_id for e in examples if e.example_id not in preds]
    if missing:
        raise ValueError(f"method output missing {len(missing)} examples, e.g. {missing[:3]}")
    for eid, rows in preds.items():
        if any(not -1 <= int(r) < n_rows for r in rows):
            raise ValueError(f"method returned out-of-range rows for {eid}")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _average(runs: list[dict]) -> dict:
    """Mean of each metric across sampling seeds, per example (None values skipped)."""
    return {eid: {m: _mean([r[eid][m] for r in runs]) for m in runs[0][eid]} for eid in runs[0]}


def _slices(examples):
    """Group examples by meta n_seeds (None, e.g. prompt-only YTM, is its own slice), in sorted order.
    Raises if a slice holds two examples of one group: siblings could leak answers into each other."""
    by_n = {}
    for e in examples:
        by_n.setdefault(e.meta.get("n_seeds"), []).append(e)
    out = []
    for n in sorted(by_n, key=lambda n: (n is not None, n or 0)):
        groups = [group_of(e) for e in by_n[n]]
        if len(set(groups)) != len(groups):
            raise ValueError(f"slice n_seeds={n} has two examples of one group")
        out.append(by_n[n])
    return out


def _call_sliced(method, slices, store, cfg, ctx, salt, mode):
    """Call `method` per slice on masked examples with opaque ids; return outputs keyed by original id."""
    preds = {}
    for sl in slices:
        masked, back = [], {}
        for e in sl:
            m = dataclasses.replace(mask_inputs(e, mode), example_id=opaque_id(e.example_id, salt))
            masked.append(m)
            back[m.example_id] = e.example_id
        out = method(masked, store, cfg, ctx)
        unknown = [k for k in out if k not in back]
        if unknown:
            raise ValueError(f"method returned unknown example ids, e.g. {unknown[:3]}")
        preds.update({back[k]: v for k, v in out.items()})
    return preds


def evaluate(method, examples, store, cfg, seeds, context=RunContext):
    """Run `method` once per seed and per n_seeds slice on mode-masked inputs with opaque ids, and
    score against the originals. Each seed reseeds random/numpy/torch and ctx.rng once. Direct seed
    vectors are limited to the masked examples' seed_video_ids.
    Returns (per_example, predictions of the first seed)."""
    slices = _slices(examples)
    salt = cfg.get("seed", 0)
    allowed = frozenset(v for e in examples for v in mask_inputs(e, cfg["mode"]).meta.get("seed_video_ids") or ())
    runs, predictions, ctx = [], None, None
    for s in seeds:
        seed_everything(s)
        if ctx is None:   # share lazily built ranker/encoder across seeds
            ctx = context(store, allowed_video_ids=allowed)
        ctx.rng = np.random.default_rng(s)
        preds = _call_sliced(method, slices, store, cfg, ctx, salt, cfg["mode"])
        _check(preds, examples, len(store.ids))
        runs.append({e.example_id: score_example(preds[e.example_id], store, e, KS) for e in examples})
        if predictions is None:
            predictions = {e.example_id: ranked_keys(preds[e.example_id], store, e, max(KS))
                           for e in examples}
    per_example = _average(runs)
    for e in examples:
        per_example[e.example_id].update(n_seeds=e.meta.get("n_seeds", len(e.seed_keys)), group=group_of(e))
    return per_example, predictions


def _log_lines(run, cfg, test_touch, n_examples, split_hash, seeds, agg, runtime):
    lines = [f"run_id: {run.run_id}", f"name: {cfg['name']}", f"method: {cfg['method']}",
             f"split: {cfg['split']} (sha256 {split_hash})", f"mode: {cfg['mode']}",
             f"catalog: {cfg['catalog']}", f"test_touch: {str(test_touch).lower()}",
             f"examples: {n_examples}", f"sampling_seeds: {seeds}", f"runtime_s: {runtime:.1f}"]
    fmt = lambda x: "na" if x is None else f"{x:.4f}"
    for part, ms in agg.items():
        lines.append(f"[{part}] guardrail_n={ms['guardrail_n']}  " + "  ".join(
            f"{m}={fmt(v['mean'])} [{fmt(v['lo'])},{fmt(v['hi'])}]" for m, v in ms.items() if isinstance(v, dict)))
    return lines


def run_config(cfg, *, allow_dirty=False, test=False, repo="."):
    """Validate, run, score, write artifacts and append the leaderboard row. Returns the RunDir."""
    if cfg["catalog"] == "pool":
        raise RunRefused("catalog 'pool' (YTM clip pool) is for the parity check only "
                         "(experiments.autoresearch.parity_seed_only); use 'full' or 'sub'")
    path = split_path(cfg["split"])
    test_touch = is_test_split(path)
    if test_touch and not test:
        raise RunRefused(f"split {cfg['split']} is a held-out file ({', '.join(HELD_OUT)}); requires --test (logged test touch)")
    if not path.exists():
        raise FileNotFoundError(f"missing split file {path}")
    t0 = time.time()
    run = start_run(cfg, repo=repo, allow_dirty=allow_dirty)
    prov = run.read_json("provenance.json")
    if test_touch:   # logged before anything runs, so a crash still counts as a touch
        leaderboard.log_test_touch({"run_id": run.run_id, "name": cfg["name"], "split": cfg["split"],
                                    "sha": prov["sha"], "dirty": prov["dirty"]})
    seed_everything(cfg["seed"])
    split_hash = file_hash(path)
    examples = for_mode(load_examples(path), cfg["mode"])
    if not examples:
        raise ValueError(f"no {cfg['mode']} examples in {path}")
    store = load_catalog(cfg["catalog"])
    cat_hash = catalog_hash(cfg["catalog"])
    seeds = [cfg["seed"] + i for i in range(int(cfg.get("sampling_seeds", 1)))]
    per_example, predictions = evaluate(resolve_method(cfg["method"]), examples, store, cfg, seeds)
    agg = aggregate(per_example, n_boot=N_BOOT, seed=cfg["seed"], group_key="group")
    runtime = time.time() - t0
    run.write_json("predictions.json", predictions)
    run.write_json("per_example.json", per_example)
    run.write_json("metrics.json", {"aggregate": agg, "sampling_seeds": seeds, "test_touch": test_touch,
                                    "n_examples": len(examples), "split_hash": split_hash,
                                    "catalog_hash": cat_hash, "dirty": prov["dirty"],
                                    "catalog_n": len(store.ids), "n_boot": N_BOOT,
                                    "meta_fields": list(META_FIELDS)})
    (run.path / "log.txt").write_text("\n".join(
        _log_lines(run, cfg, test_touch, len(examples), split_hash, seeds, agg, runtime)) + "\n")
    leaderboard.append({
        "run_id": run.run_id, "name": cfg["name"], "method": cfg["method"], "mode": cfg["mode"],
        "split": cfg["split"], "catalog": cfg["catalog"], "config_hash": config_hash(cfg),
        "sha": prov["sha"], "dirty": prov["dirty"], "split_hash": split_hash, "catalog_hash": cat_hash,
        "catalog_n": len(store.ids), "test_touch": test_touch, "metrics": agg,
        "runtime_s": round(runtime, 2)})
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--test", action="store_true", help=f"allow held-out splits {HELD_OUT} (logged test touch)")
    ap.add_argument("--repo", default=".", help="git repo whose state is recorded")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        run = run_config(cfg, allow_dirty=a.allow_dirty, test=a.test, repo=a.repo)
    except RunRefused as err:
        sys.exit(str(err))
    print((run.path / "log.txt").read_text(), end="")
    print(f"run dir: {run.path}")
    return run


if __name__ == "__main__":
    main()
