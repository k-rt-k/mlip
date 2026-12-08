"""Score one method config end to end and log it to the leaderboard.

CLI: python -m evaluation.run --config experiments/autoresearch/configs/<x>.yaml [--allow-dirty] [--test]
Writes predictions.json, per_example.json, metrics.json and log.txt into the run directory and
appends one leaderboard row. `split: ytm-test` or `mpd-test` is refused unless --test is passed; the
touch is logged to autoresearch/test_touches.jsonl before the method runs. Config key
`sampling_seeds` (default 1) runs the method once per seed `seed + i`, reseeding numpy/torch/random.
`catalog: pool` (YTM clip pool) exists for the parity check only and is refused here; `full+pool` is allowed
but reads ytm-test metadata, so on any other split it logs a touch too (row `test_touch` stays false).
"""
import argparse
import dataclasses
import hashlib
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


def opaque_key(path) -> bytes:
    """Harness-only key for opaque example ids. Differs from the published split hash, so the ids
    cannot be recomputed from metrics.json, log.txt or the leaderboard."""
    return hashlib.sha256(b"mlip-opaque-id\0" + Path(path).read_bytes()).digest()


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


def _call_sliced(method, slices, store, cfg, ctxs, key, mode, shared):
    """Call `method` per slice on masked examples (opaque ids, ordered by id) with that slice's own
    context; return outputs keyed by original id."""
    preds = {}
    for sl, ctx in zip(slices, ctxs):
        masked, back = [], {}
        for e in sl:
            m = dataclasses.replace(mask_inputs(e, mode), example_id=opaque_id(e.example_id, key))
            if m.example_id in back:
                raise ValueError("opaque id collision")
            masked.append(m)
            back[m.example_id] = e.example_id
        masked.sort(key=lambda m: m.example_id)
        out = method(masked, store, cfg, ctx)
        _share(ctx, ctxs, shared)
        unknown = [k for k in out if k not in back]
        if unknown:
            raise ValueError(f"method returned unknown example ids, e.g. {unknown[:3]}")
        preds.update({back[k]: v for k, v in out.items()})
    return preds


def _slice_contexts(context, store, slices, mode):
    """One context per slice, so `allowed_video_ids` / direct vectors hold only that slice's seeds."""
    return [context(store, allowed_video_ids=frozenset(
        v for e in sl for v in mask_inputs(e, mode).meta.get("seed_video_ids") or ())) for sl in slices]


def _share(built, ctxs, shared):
    """Reuse the expensive lazily built ranker and text encoder across the slice contexts."""
    shared["ranker"] = shared.get("ranker") or getattr(built, "_ranker", None)
    shared["encode"] = shared.get("encode") or built.encode_text
    for c in ctxs:
        if shared["ranker"] is not None and getattr(c, "_ranker", 1) is None:
            c._ranker = shared["ranker"]
        if shared["encode"] is not None and c.encode_text is None:
            c.encode_text = shared["encode"]


def evaluate(method, examples, store, cfg, seeds, *, key, context=RunContext):
    """Run `method` once per seed and per n_seeds slice on mode-masked inputs with opaque ids, and
    score against the originals. `key` (harness-only secret, e.g. the split hash) derives the ids.
    Each seed reseeds random/numpy/torch and one rng shared by the slice contexts. Each slice has its
    own context, so no run-wide seed-id set is visible. Returns (per_example, predictions of seed 1)."""
    ids = [e.example_id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example ids")
    slices = _slices(examples)
    shared, ctxs = {}, None
    runs, predictions = [], None
    for s in seeds:
        seed_everything(s)
        if ctxs is None:
            ctxs = _slice_contexts(context, store, slices, cfg["mode"])
        rng = np.random.default_rng(s)
        for c in ctxs:
            c.rng = rng
        preds = _call_sliced(method, slices, store, cfg, ctxs, key, cfg["mode"], shared)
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
                         "(experiments.autoresearch.parity_seed_only); use 'full', 'sub' or 'full+pool'")
    path = split_path(cfg["split"])
    test_touch = is_test_split(path)
    if test_touch and not test:
        raise RunRefused(f"split {cfg['split']} is a held-out file ({', '.join(HELD_OUT)}); requires --test (logged test touch)")
    if not path.exists():
        raise FileNotFoundError(f"missing split file {path}")
    t0 = time.time()
    run = start_run(cfg, repo=repo, allow_dirty=allow_dirty)
    prov = run.read_json("provenance.json")
    touch = {"run_id": run.run_id, "name": cfg["name"], "split": cfg["split"], "sha": prov["sha"],
             "dirty": prov["dirty"]}
    if test_touch:   # logged before anything runs, so a crash still counts as a touch
        leaderboard.log_test_touch(touch)
    elif cfg["catalog"].startswith("full+pool"):   # pool rows are keyed with held-out ytm-test track metadata
        leaderboard.log_test_touch({**touch, "reason": f"{cfg['catalog']} reads ytm-test metadata"})
    seed_everything(cfg["seed"])
    split_hash = file_hash(path)
    examples = for_mode(load_examples(path), cfg["mode"])
    if not examples:
        raise ValueError(f"no {cfg['mode']} examples in {path}")
    store = load_catalog(cfg["catalog"])
    cat_hash = catalog_hash(cfg["catalog"])
    seeds = [cfg["seed"] + i for i in range(int(cfg.get("sampling_seeds", 1)))]
    per_example, predictions = evaluate(resolve_method(cfg["method"]), examples, store, cfg, seeds, key=opaque_key(path))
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
