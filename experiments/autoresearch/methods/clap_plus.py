"""clap_plus: improved CLAP only (no co-occurrence, no title matching), routed per example.

- seeds only: seed centroid (direct seed vectors, else catalog rows) -> top `seeds.candidate_k`
  -> popularity rerank (pop_rerank scoring; mpd-dev winner candidate_k 5000, beta 4).
- text only: trained adapter on the CLAP text vector -> nearest audio -> popularity rerank, as
  stack's adapter fallback (candidate_k 20000, beta 8).
- text + seeds: normalise(w * adapter vector + (1 - w) * seed centroid) -> top `both.candidate_k`
  -> popularity rerank. `both.w` = 0.3 from the mpd-dev sweep (P@5 w 0.1 .098, 0.2 .098, 0.3 .098, 0.5 .092, 0.7 .084:
  a plateau at 0.1-0.3; its most text-weighted point, since dev prompts are playlist titles).
- no usable signal (no text and no seed vector), or an empty list: `pop.popular`.
Seeds with no vector (not in the catalog, no direct vector) are ignored. Nested cfg `seeds`, `text`,
`both` override DEFAULTS; top level `k_out`. Branch counts are printed per call as
`clap_plus-branches {...}`.
"""
import numpy as np

from experiments.autoresearch.methods import adapter, pop
from experiments.autoresearch.methods.baselines import K_OUT, centroid
from experiments.autoresearch.methods.stack import ADAPTER_CKPT

DEFAULTS = {"seeds": {"candidate_k": 5000, "beta": 4.0},
            "text": {"checkpoint": ADAPTER_CKPT, "candidate_k": 20000, "beta": 8.0},
            "both": {"w": 0.3, "candidate_k": 20000, "beta": 8.0}}
BRANCHES = ("seeds", "text", "both", "popular")


def options(cfg: dict, branch: str) -> dict:
    """DEFAULTS[branch] overridden by cfg[branch], plus k_out."""
    return {**DEFAULTS[branch], **cfg.get(branch, {}), "k_out": cfg.get("k_out", K_OUT)}


def blend(text_vec, seed_vec, w: float) -> np.ndarray | None:
    """normalise(w * text + (1 - w) * seeds) as float32; None if it cancels out."""
    q = w * np.asarray(text_vec, "float64") + (1 - w) * np.asarray(seed_vec, "float64")
    n = np.linalg.norm(q)
    return (q / n).astype("float32") if n > 0 else None


def route(examples, store, cfg, ctx) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """({example_id: branch}, {example_id: query vector}) for every example."""
    with_text = [e for e in examples if e.prompt is not None]
    texts = adapter.adapter_queries(with_text, store, options(cfg, "text"), ctx) if with_text else {}
    w = options(cfg, "both")["w"]
    branch, queries = {}, {}
    for e in examples:
        t, c = texts.get(e.example_id), centroid(ctx.seed_vectors(e))
        q = blend(t, c, w) if t is not None and c is not None else None
        if q is not None:
            branch[e.example_id], queries[e.example_id] = "both", q
        elif t is not None:
            branch[e.example_id], queries[e.example_id] = "text", t
        elif c is not None:
            branch[e.example_id], queries[e.example_id] = "seeds", c
        else:
            branch[e.example_id] = "popular"
    return branch, queries


def clap_plus(examples, store, cfg, ctx):
    branch, queries = route(examples, store, cfg, ctx)
    out = {}
    for name in ("seeds", "text", "both"):
        group = [e for e in examples if branch[e.example_id] == name]
        if group:
            out.update(pop.rerank_queries(queries, group, store, options(cfg, name), ctx))
    empty = [e for e in examples if not out.get(e.example_id)]
    for e in empty:
        branch[e.example_id] = "popular"
    if empty:
        out.update(pop.popular(empty, store, {"k_out": cfg.get("k_out", K_OUT)}, ctx))
    counts = {b: n for b in BRANCHES if (n := sum(v == b for v in branch.values()))}
    print("clap_plus-branches", counts)
    return out
