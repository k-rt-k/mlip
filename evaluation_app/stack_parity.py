"""Served stack vs harness parity on MPD-dev (run on the DGX; uses the local CLAP TextEncoder).

python -m evaluation_app.stack_parity --bundle DIR --n 200 [--seed 0]

Samples whole MPD-dev playlists (both n_seeds examples each) until >= n examples. Per mode
(prompt, seeds, both): (a) the harness path, `stack` per n_seeds slice on masked inputs as
`evaluation.run` calls it, over `load_catalog("full")` from the data root with the final
`final-stack-<mode>-mpd-test.yaml` options; (b) the serving path, the same masked Examples one at
a time through `StackRecommender` (bundle-loaded store, ctx and per-request cfg via `run_stack`).
Prints per mode how many top-50 row lists differ; exits 1 if any differ.
"""
import argparse
import gc
import sys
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
from evaluation_app.stack_service import StackRecommender
from experiments.autoresearch.methods import adapter, cooc, title
from experiments.autoresearch.methods.stack import stack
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


def _context(encode, ranker):
    def make(store, allowed_video_ids=frozenset()):
        ctx = RunContext(store, encode_text=encode, allowed_video_ids=allowed_video_ids)
        ctx._ranker = ranker
        return ctx
    return make


def harness_rows(examples, encode, key) -> dict:
    """{mode: {example_id: rows}} from the harness call pattern over the full catalog."""
    store = load_catalog("full")
    make = _context(encode, NumpyExactIndex(store.vectors))
    out = {}
    for mode, name in MODES.items():
        cfg = {**yaml.safe_load((CONFIGS / name).read_text()), "k_out": TOP}
        exs = for_mode(examples, mode)
        slices = _slices(exs)
        out[mode] = _call_sliced(stack, slices, store, cfg, _slice_contexts(make, store, slices, mode),
                                 key, mode, {})
    return out


def serving_rows(examples, encode, bundle, root) -> dict:
    """{mode: {example_id: rows}} through StackRecommender (switches MLIP_DATA to the bundle)."""
    index = RetrievalIndex.load(root / "serving" / "index")
    rec = StackRecommender(Catalog(index, root / "serving" / "evaluation-app-lookup.sqlite"), bundle, encode)
    return {mode: {e.example_id: rec.run(mask_inputs(e, mode)) for e in for_mode(examples, mode)}
            for mode in MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = data_root()                       # captured before load_bundle points MLIP_DATA at the bundle
    split = root / "splits" / "v1" / "mpd-dev.jsonl"
    examples = sample_playlists(load_examples(split), args.n, args.seed)
    encode = TextEncoder(revision=CLAP_REVISION).encode   # cache dir fixed now, under the data root
    a = harness_rows(examples, encode, opaque_key(split))
    for mod in (adapter, cooc, title):       # drop the harness store before building the serving one
        mod._CACHE.clear()
    gc.collect()
    b = serving_rows(examples, encode, args.bundle, root)
    failed = False
    for mode in MODES:
        diff = sorted(i for i in a[mode] if list(a[mode][i][:TOP]) != list(b[mode][i][:TOP]))
        failed |= bool(diff)
        print(f"{mode}: {len(diff)}/{len(a[mode])} top-{TOP} lists differ" + (f", e.g. {diff[:5]}" if diff else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
