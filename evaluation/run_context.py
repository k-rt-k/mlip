"""Per-run services handed to methods: ranker, cached CLAP text vectors, seed vectors and RNG.

Everything heavy is built lazily, so prompt-free runs never load CLAP and tests can inject fakes.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from evaluation.catalog_store import CatalogStore, load_direct_seed_vectors
from evaluation.examples import Example


def make_ranker(vectors):
    """Exact ranker over catalog vectors: GPU when available, else the CPU float32 twin."""
    import torch
    from retrieval.gpu_rank import GpuExactIndex, NumpyExactIndex
    return GpuExactIndex(vectors) if torch.cuda.is_available() else NumpyExactIndex(vectors)


def _default_encoder():
    from autoresearch.text_cache import CLAP_REVISION, TextEncoder
    return TextEncoder(revision=CLAP_REVISION).encode


@dataclass
class RunContext:
    store: CatalogStore
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    encode_text: Callable[[list[str]], np.ndarray] | None = None   # default: cached CLAP TextEncoder
    direct_seeds: dict[str, np.ndarray] | None = None              # default: run-scoped, see _direct
    allowed_video_ids: frozenset = frozenset()                     # seed video ids of this run's inputs
    _ranker: object = field(default=None, init=False, repr=False)

    @property
    def ranker(self):
        """Object with .search(queries, k, *, exclude=None, mask=None) -> (scores, rows)."""
        if self._ranker is None:
            self._ranker = make_ranker(self.store.vectors)
        return self._ranker

    def text_vectors(self, texts) -> np.ndarray:
        """(N, D) normalised CLAP text embeddings, in input order."""
        if self.encode_text is None:
            self.encode_text = _default_encoder()
        return np.asarray(self.encode_text(list(texts)), dtype="float32")

    def _direct(self) -> dict:
        """Direct CLAP vectors for this run's seed video ids only. The ytm-eval files also hold
        hidden/reference songs, so the full map is filtered before it is stored on the context."""
        if self.direct_seeds is None:
            ids = self.allowed_video_ids
            self.direct_seeds = {v: x for v, x in load_direct_seed_vectors().items() if v in ids} if ids else {}
        return self.direct_seeds

    def seed_vectors(self, ex: Example) -> np.ndarray:
        """Seed vectors, one per distinct recording key, in `ex.seed_keys` order.

        Mapping: `seed_keys[i]` is the key of the i-th seed and, for YTM, aligns positionally with
        `meta["seed_video_ids"][i]` (both are built from the same seed track list in
        `evaluation/ytm_test.py`). `seed_ids` are catalog rows matched by key, possibly several
        rows per key, so they are mapped back to keys via `store.keys`. Per key we use the direct
        CLAP vector of its first video that has one (as the deployed `Catalog.shortlist` does),
        else the first catalog row in `seed_ids` order; keys with neither are skipped. Catalog seed
        rows whose key is absent from `seed_keys` are appended last so no catalog seed is lost.
        """
        vids = ex.meta.get("seed_video_ids") or []
        if vids and len(vids) != len(ex.seed_keys):
            raise ValueError(f"{ex.example_id}: seed_video_ids and seed_keys differ in length")
        direct = self._direct() if vids else {}
        direct_of: dict[str, np.ndarray] = {}
        for key, vid in zip(ex.seed_keys, vids):
            if vid in direct:
                direct_of.setdefault(key, direct[vid])
        row_of: dict[str, int] = {}
        for sid in ex.seed_ids:
            r = self.store.row_of.get(sid)
            if r is not None:
                row_of.setdefault(self.store.keys[r], r)
        out = []
        keys = list(dict.fromkeys(ex.seed_keys))
        keys += [k for k in row_of if k not in set(keys)]
        for key in keys:
            if key in direct_of:
                out.append(direct_of[key])
            elif key in row_of:
                out.append(self.store.vectors[row_of[key]])
        dim = self.store.vectors.shape[1]
        return np.asarray(out, dtype="float32").reshape(len(out), dim)
