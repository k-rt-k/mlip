"""adapter_text (prompt mode): CLAP text vector of the normalised prompt -> trained adapter -> exact
search; optional popularity rerank with pop_rerank's scoring (z-scored sim + beta*log1p(occ)).

Config: `checkpoint` (dir relative to the data root, written by `experiments.autoresearch.train_adapter`),
`candidate_k`, `beta` (0 = similarity order). The catalog's ids must start with the checkpoint's id list
(full+pool extends full) with a matching train-matrix cache stamp, and its CLAP revision must be the
encoder's, or the method refuses.
"""
import json

import numpy as np

from autoresearch.paths import data_path
from autoresearch.text_cache import CLAP_REVISION
from experiments.autoresearch.methods.baselines import K_OUT, out_len, seed_rows
from experiments.autoresearch.methods.pop import _rerank, _select
from experiments.autoresearch.methods.title import normalize

_CACHE: dict = {}


def check_meta(meta: dict, store, path: str) -> None:
    """Refuse checkpoints trained on another train matrix (id prefix) or CLAP revision."""
    from experiments.autoresearch.train_ltr import check_train_stamp
    check_train_stamp(meta["train_matrix_stamp"], store, path)
    if meta["config"].get("clap_revision") != CLAP_REVISION:
        raise RuntimeError(f"{path}: CLAP revision differs from the text encoder's")


def check_excludes(path: str, buckets) -> None:
    """Refuse a checkpoint whose training excluded fewer title buckets than `buckets` (absent = none)."""
    meta = json.loads((data_path(path) / "meta.json").read_text())
    have = set(meta["config"].get("exclude_buckets") or ())
    if not set(buckets) <= have:
        raise RuntimeError(f"{path}: trained excluding buckets {sorted(have)}, "
                           f"missing {sorted(set(buckets) - have)}")


def load_checkpoint(path: str, store) -> dict:
    """Adapter weights (+ arch), verified against the store (cached per path and store)."""
    hit = _CACHE.get((path, id(store)))
    if hit is None:
        d = data_path(path)
        meta = json.loads((d / "meta.json").read_text())
        check_meta(meta, store, path)
        with np.load(d / "weights.npz") as w:
            hit = _CACHE[(path, id(store))] = {**{k: w[k].astype("float64") for k in w.files}, "arch": meta["config"]["arch"]}
    return hit


def apply_adapter(ad: dict, t: np.ndarray) -> np.ndarray:
    """normalise(W t + b [+ W2 relu(W1 t + b1) + b2]) in float64 on CPU (deterministic)."""
    t = np.asarray(t, "float64")
    q = t @ np.asarray(ad["lin_weight"], "float64").T + ad["lin_bias"]
    if ad["arch"] == "mlp":
        h = np.maximum(t @ np.asarray(ad["mlp_0_weight"], "float64").T + ad["mlp_0_bias"], 0)
        q = q + h @ np.asarray(ad["mlp_2_weight"], "float64").T + ad["mlp_2_bias"]
    return (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).astype("float32")


def adapter_queries(examples, store, cfg, ctx) -> dict[str, np.ndarray]:
    ad = load_checkpoint(cfg["checkpoint"], store)
    ex = [e for e in examples if e.prompt is not None]
    if not ex:
        return {}
    q = apply_adapter(ad, ctx.text_vectors([normalize(e.prompt) or e.prompt for e in ex]))
    return {e.example_id: v for e, v in zip(ex, q)}


def adapter_text(examples, store, cfg, ctx):
    out = {e.example_id: [] for e in examples}
    qs = adapter_queries(examples, store, cfg, ctx)
    todo = [e for e in examples if e.example_id in qs]
    if not todo:
        return out
    k = min(cfg.get("candidate_k", 5000), len(store.ids))
    sc, rows = ctx.ranker.search(np.stack([qs[e.example_id] for e in todo]), k,
                                 exclude=[seed_rows(e, store) for e in todo])
    for e, s, r in zip(todo, sc, rows):
        m = r >= 0
        rr, _ = _rerank(s[m].astype("float64"), r[m], store, cfg.get("beta", 0.0))
        out[e.example_id] = _select(rr, store, e, cfg, out_len(e, cfg.get("k_out", K_OUT)))
    return out
