"""Served bundle arm (stack or clap_plus) vs harness parity on MPD-dev (run on the DGX; uses the local
CLAP TextEncoder).

python -m evaluation_app.stack_parity --bundle DIR --n 200 [--seed 0] [--free-text {trend,descriptive}]

The arm is the bundle's (`stack.json` or `clap_plus.json`). Samples whole MPD-dev playlists (both
n_seeds examples each) until >= n examples. Per mode (prompt, seeds, both): (a) the harness path, the
arm's method per n_seeds slice on masked inputs as `evaluation.run` calls it, over
`load_catalog("full")` from the data root, with the final `final-stack-<mode>-mpd-test.yaml` options
(stack) or the bundle's clap_plus.json options (clap_plus, every mode); (b) the serving path, the
same masked Examples one at a time through `BundleRecommender` (bundle-loaded store, ctx and
per-request cfg via `run_method`).
Prints per mode how many top-50 row lists differ and the serving branch counts; exits 1 if any differ.
--free-text replaces every sampled prompt (both paths) so unmatched-title requests exercise the
`none/adapter` fallback: `trend` = the frozen temporal trend prompts (term and paraphrase
round-robin; many still match a title), `descriptive` = seeded template sentences (mood, genre,
setting) long enough that few reach the TF-IDF title threshold. Neither touches test prompts.
"""
import argparse
import dataclasses
import gc
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from autoresearch.paths import data_root
from autoresearch.text_cache import CLAP_REVISION, TextEncoder
from evaluation.catalog_store import load_catalog
from evaluation.examples import for_mode, load_examples, mask_inputs
from evaluation.run import _call_sliced, _slice_contexts, _slices, opaque_key
from evaluation.run_context import RunContext
from evaluation.scoring import group_of
from evaluation_app.retrieval_service import Catalog
from evaluation_app.stack_service import ARMS, META_KEYS, BundleRecommender, bundle_arm
from experiments.autoresearch.methods import adapter, cooc, title
from retrieval import RetrievalIndex
from retrieval.gpu_rank import NumpyExactIndex

CONFIGS = Path(__file__).resolve().parents[1] / "experiments" / "autoresearch" / "configs"
MODES = {"prompt": "final-stack-prompt-s0.5-mpd-test.yaml", "seeds": "final-stack-seeds-mpd-test.yaml",
         "both": "final-stack-both-s0.5-mpd-test.yaml"}
TOP = 50


def sample_playlists(examples, n, seed):
    """Whole playlists (all sibling examples) in a seeded random order until >= n examples."""
    groups = {}
    for e in examples:
        groups.setdefault(group_of(e), []).append(e)
    out = []
    for g in np.random.default_rng(seed).permutation(sorted(groups)):
        if len(out) >= n:
            break
        out += groups[g]
    return out


MOODS = ["mellow", "upbeat", "melancholy", "dreamy", "aggressive", "warm", "eerie", "nostalgic",
         "euphoric", "brooding", "playful", "tender"]
GENRES = ["synth pop", "acoustic folk", "jazz piano", "garage rock", "deep house", "soul ballads",
          "bossa nova", "trap", "shoegaze", "bluegrass", "disco", "ambient electronica"]
SETTINGS = ["a late night drive through an empty city", "cooking dinner with friends on a sunday",
            "a long train ride through the mountains", "studying in a quiet library before exams",
            "a sunrise run along the beach", "cleaning the apartment on a rainy afternoon",
            "a slow dance at a small wedding", "getting ready before a night out downtown",
            "reading by the fireplace in winter", "a road trip across the desert with the windows down"]


def descriptive_prompts(n, seed) -> list[str]:
    """`n` distinct seeded sentences 'mood genre songs for setting' (12*12*10 = 1440 possible)."""
    combos = [(m, g, s) for m in MOODS for g in GENRES for s in SETTINGS]
    pick = np.random.default_rng(seed).permutation(len(combos))[:n]
    return [f"{combos[i][0]} {combos[i][1]} songs for {combos[i][2]}" for i in pick]


def free_text(examples, source="trend", seed=0) -> list:
    """Copies of `examples` with prompts round-robin from `source` ('trend' pairs or 'descriptive')."""
    if source == "trend":
        from experiments.temporal.word_usage import trend_pairs
        texts = [text for pair in trend_pairs() for text in pair]
    else:
        texts = descriptive_prompts(len(examples), seed)
    return [dataclasses.replace(e, prompt=texts[i % len(texts)]) for i, e in enumerate(examples)]


def _context(encode, ranker):
    def make(store, allowed_video_ids=frozenset()):
        ctx = RunContext(store, encode_text=encode, allowed_video_ids=allowed_video_ids)
        ctx._ranker = ranker
        return ctx
    return make


def harness_cfgs(arm, bundle) -> dict:
    """{mode: harness cfg}: stack's final per-mode configs; clap_plus's bundle options for every mode."""
    if arm == "stack":
        return {mode: {**yaml.safe_load((CONFIGS / name).read_text()), "k_out": TOP} for mode, name in MODES.items()}
    opts = json.loads((Path(bundle) / f"{arm}.json").read_text())
    return {mode: {**{k: v for k, v in opts.items() if k not in META_KEYS}, "k_out": TOP} for mode in MODES}


def harness_rows(examples, encode, key, arm, cfgs) -> dict:
    """{mode: {example_id: rows}} from the harness call pattern over the full catalog."""
    store = load_catalog("full")
    make = _context(encode, NumpyExactIndex(store.vectors))
    out = {}
    for mode, cfg in cfgs.items():
        exs = for_mode(examples, mode)
        slices = _slices(exs)
        out[mode] = _call_sliced(ARMS[arm].method, slices, store, cfg, _slice_contexts(make, store, slices, mode),
                                 key, mode, {})
    return out


def serving_rows(examples, encode, bundle, root) -> tuple[dict, dict]:
    """({mode: {example_id: rows}}, {mode: branch counts}) through BundleRecommender (switches
    MLIP_DATA to the bundle)."""
    index = RetrievalIndex.load(root / "serving" / "index")
    rec = BundleRecommender(Catalog(index, root / "serving" / "evaluation-app-lookup.sqlite"), bundle, encode)
    rows, branches = {}, {}
    for mode in MODES:
        before = Counter(rec.branches)
        rows[mode] = {e.example_id: rec.run(mask_inputs(e, mode)) for e in for_mode(examples, mode)}
        branches[mode] = dict(sorted((Counter(rec.branches) - before).items()))
    return rows, branches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--free-text", nargs="?", const="trend", choices=("trend", "descriptive"),
                        help="replace prompts with free text (default trend)")
    args = parser.parse_args()
    root = data_root()                       # captured before load_bundle points MLIP_DATA at the bundle
    split = root / "splits" / "v1" / "mpd-dev.jsonl"
    examples = sample_playlists(load_examples(split), args.n, args.seed)
    if args.free_text:
        examples = free_text(examples, args.free_text, args.seed)
    encode = TextEncoder(revision=CLAP_REVISION).encode   # cache dir fixed now, under the data root
    arm = bundle_arm(args.bundle)
    a = harness_rows(examples, encode, opaque_key(split), arm, harness_cfgs(arm, args.bundle))
    for mod in (adapter, cooc, title):       # drop the harness store before building the serving one
        mod._CACHE.clear()
    gc.collect()
    b, branches = serving_rows(examples, encode, args.bundle, root)
    failed = False
    for mode in MODES:
        diff = sorted(i for i in a[mode] if list(a[mode][i][:TOP]) != list(b[mode][i][:TOP]))
        failed |= bool(diff)
        print(f"{arm} {mode}: {len(diff)}/{len(a[mode])} top-{TOP} lists differ" + (f", e.g. {diff[:5]}" if diff else ""))
        print(f"{mode} serving branches: {branches[mode]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
