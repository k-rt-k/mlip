"""Deployable stack: one method composing the phase-2 winners for every mode.

Seed side: warm seeds (catalog rows) run RP3beta + playlist-kNN (fuse2); cold seeds (no catalog row,
only a CLAP vector, or simulated via `cold_frac`) become CLAP-neighbour proxies (cold.bridge_knn).
Prompt side: title signal when the normalised title matches exactly or by TF-IDF >= `title_min_sim`,
else the CLAP fallback (`fallback`: adapter | pop_rerank | learned). Both: weighted `norm` fusion of the two lists (w5/w20 as fuse2).
Semantic titles: `title.title_match` clap|union (CLAP text cosine; `title_min_clap`, `clap_p`, `clap_min_count`).
Title-out: `title_exclude_buckets` (hide hash buckets of titles), `title_dup_sim` (drop near-duplicates).
Title blend: `title_blend` clap (default) | fallback (merge title list with the fallback list, weight `title_blend_lam`).
Nested cfg: `cf` (beta, rho, K, p, v), `bridge` (bridge_b, min_occ, q, alpha, gamma), `title`
(title_clap options), `fallback_opts`; top level: norm, cand_k, bridge_w, k_out.
Branch counts are printed per call as `stack-branches {...}`.
"""
import json

import numpy as np

from autoresearch.paths import data_path
from experiments.autoresearch.methods import adapter, cold, fallback_rerank, pop, title as T
from experiments.autoresearch.methods.baselines import K_OUT, distinct_rows, out_len, seed_rows
from experiments.autoresearch.methods.cf import _ordered_seeds, pknn_scores, rp3_scores
from experiments.autoresearch.methods.cooc import _top
from experiments.autoresearch.methods.fuse import _weight
from experiments.autoresearch.methods.fuse2 import _add


def cold_key_vectors(ex, ctx, store) -> list[np.ndarray]:
    """CLAP vectors of seed recording keys that have no catalog row, in `ex.seed_keys` order.

    Same alignment as `RunContext.seed_vectors`: `seed_keys[i]` pairs positionally with
    `meta["seed_video_ids"][i]`; a key's vector is its first video's direct vector. A key is warm
    when some `seed_ids` row carries it (`store.keys`); keys without a direct vector are skipped.
    """
    vids = ex.meta.get("seed_video_ids") or []
    if not vids:
        return []
    if len(vids) != len(ex.seed_keys):
        raise ValueError(f"{ex.example_id}: seed_video_ids and seed_keys differ in length")
    direct = ctx._direct()
    warm = {store.keys[store.row_of[i]] for i in ex.seed_ids if i in store.row_of}
    out, seen = [], set()
    for key, vid in zip(ex.seed_keys, vids):
        if key in warm or key in seen or vid not in direct:
            continue
        seen.add(key)
        out.append(np.asarray(direct[vid], dtype="float32"))
    return out


def _seed_parts(examples, store, cfg, ctx):
    """{example_id: (warm ordered rows, cold vectors, all seed rows)} with natural + simulated cold."""
    parts = {}
    for e in examples:
        seeds, ordered = seed_rows(e, store), _ordered_seeds(e, store)
        vecs = cold_key_vectors(e, ctx, store)
        if cfg.get("cold_frac"):
            cold_rows = set(cold.split_cold(seeds, cfg)[1])
            vecs += list(store.vectors[sorted(cold_rows)])
            ordered = np.asarray([r for r in ordered if r not in cold_rows], dtype=np.int64)
        parts[e.example_id] = (ordered, vecs, seeds)
    return parts


def _seed_total(e, part, prox, store, cfg, how, total):
    """Add the seed-side lists of one example into `total`; return the branch label."""
    warm, vecs, _ = part
    sc, ck, bc = cfg.get("cf", {}), cfg.get("cand_k", 500), cfg.get("bridge", {})
    if len(warm):
        for fn, w in ((lambda: rp3_scores(store, warm, sc.get("beta", 0.1), sc.get("rho", 0.0)), 1.0),
                      (lambda: pknn_scores(store, warm, sc.get("K", 2000), sc.get("p", 2), sc.get("rho", 0.0)),
                       sc.get("v", 0.5))):
            s = fn()
            if s is not None:
                rows = _top(s, store, ck)
                _add(total, rows, s[rows], w, how)
    if len(vecs):
        s = cold.bridged_scores(store, list(warm), prox, bc.get("alpha", 0.3), bc.get("gamma", 0.5))
        if s is not None:
            s[list(part[2])] = 0
            if s.any():
                rows = _top(s, store, ck)
                _add(total, rows, s[rows], cfg.get("bridge_w", 1.0) if len(warm) else 1.0, how)
    return ("cold+warm" if len(warm) else "cold") if len(vecs) else ("warm" if len(warm) else "none")


def title_match_kind(examples, store, cfg, ctx=None) -> dict[str, str]:
    """Per example with a prompt: 'exact'; 'tfidf' (best char n-gram cosine >= title_min_sim);
    'semantic' (best CLAP text cosine >= title_min_clap, default 0.8; `title.title_match` clap|union,
    needs ctx); else 'none'. clap skips the TF-IDF branch; union tries tfidf first."""
    tc = _title_cfg(cfg)
    mode = T.title_match_mode(tc)
    if mode != "tfidf" and ctx is None:
        raise ValueError(f"title_match {mode!r} needs ctx (CLAP text vectors)")
    idx = T._index(store, frozenset(cfg.get("title_exclude_buckets", ())))
    dup, thr, out = cfg.get("title_dup_sim"), cfg.get("title_min_sim", 0.5), {}
    miss = []
    for e in examples:
        if e.prompt is None:
            continue
        n = T.normalize(e.prompt)
        if dup is None and n in idx.tid:
            out[e.example_id] = "exact"
        else:
            miss.append((e.example_id, n, e.prompt))
    if miss:
        norms = [n for _, n, _ in miss]
        tf = idx.best_sim(norms, max_sim=dup) if mode != "clap" else np.zeros(len(miss))
        if mode != "tfidf":
            q = T.semantic_queries([n or t for _, n, t in miss], ctx)
            top = idx.semantic_top(norms, q, ctx, 1, tc.get("clap_min_count", 2), 0.0, dup)
            cs = [float(c[0]) if len(c) else 0.0 for _, c in top]
        for i, (eid, _, _) in enumerate(miss):
            if mode != "clap" and tf[i] >= thr and tf[i] > 0:
                out[eid] = "tfidf"
            elif mode != "tfidf" and cs[i] >= tc["title_min_clap"] and cs[i] > 0:
                out[eid] = "semantic"
            else:
                out[eid] = "none"
    return out


ADAPTER_CKPT = "autoresearch/checkpoints/adapter-9c18197c81d1"


def _fallback(cfg):
    """(method, cfg) of the unmatched-title prompt fallback: `fallback` = 'adapter' (default,
    adapter_text), 'pop_rerank' (CLAP + popularity) or 'learned' (fallback_rerank; its feature options
    come from `fallback_opts.checkpoint`); options in `fallback_opts`."""
    kind = cfg.get("fallback", "adapter")
    base = {"candidate_k": 20000, "beta": 8.0, "k_out": cfg.get("k_out", K_OUT)}
    if kind == "adapter":
        return adapter.adapter_text, {"checkpoint": ADAPTER_CKPT, **base, **cfg.get("fallback_opts", {})}
    if kind == "pop_rerank":
        return pop.pop_rerank, {"query": "text", **base, **cfg.get("fallback_opts", {})}
    if kind == "learned":
        opts = cfg.get("fallback_opts", {})
        if "checkpoint" not in opts:
            raise ValueError("fallback: learned needs fallback_opts.checkpoint (a fallback-rerank dir)")
        return fallback_rerank.fallback_rerank, {"k_out": base["k_out"], **opts}
    raise ValueError(f"unknown fallback {kind!r}")


def _title_cfg(cfg):
    return {"lam": 0.95, "template": "raw", "m": 20, "p": 1.0, "alpha": 0.0,
            "title_min_clap": cfg.get("title_min_clap", 0.8), **cfg.get("title", {}),
            "k_out": cfg.get("k_out", K_OUT), "exclude_buckets": cfg.get("title_exclude_buckets", []),
            "dup_sim": cfg.get("title_dup_sim")}


def _fallback_adapter_ckpt(cfg):
    """Adapter checkpoint behind the fallback, or None (pop_rerank has none)."""
    kind, opts = cfg.get("fallback", "adapter"), cfg.get("fallback_opts", {})
    if kind == "adapter":
        return opts.get("checkpoint", ADAPTER_CKPT)
    if kind == "learned":
        meta = json.loads((data_path(opts["checkpoint"]) / "meta.json").read_text())
        return meta["adapter_checkpoint"]
    return None


def _title_out_guard(store, cfg):
    """Title-out: checkpoints must exclude the same buckets; log and verify no excluded title is reachable."""
    ex = sorted(cfg.get("title_exclude_buckets", ()))
    if not ex:
        return
    for ck in (_fallback_adapter_ckpt(cfg), cfg.get("title", {}).get("adapter_checkpoint")):
        if ck:
            adapter.check_excludes(ck, ex)
    idx = T._index(store, frozenset(ex))
    info = {"exclude": ex, "n_excluded": idx.n_excluded, "reachable_excluded": idx.reachable_excluded(),
            "dup_sim": cfg.get("title_dup_sim")}
    print("title-out", info)
    if info["reachable_excluded"]:
        raise RuntimeError(f"title-out leak: {info}")


def _blend_title_fallback(group, store, cfg, ctx, fb_fn, fb_cfg):
    """{eid: rows}: lam_b * rank-norm(title list) + (1-lam_b) * rank-norm(fallback list) per request over
    the union of each top POOL. lam_b = `title_blend_lam` (0.5), times match sim if `title.lam_mode: sim`.
    Popularity-fallback titles contribute no title list (fallback alone)."""
    tc = _title_cfg(cfg)
    if tc.get("lam_mode", "fixed") not in ("fixed", "sim"):
        raise ValueError(f"unknown lam_mode {tc['lam_mode']!r}")
    lam = cfg.get("title_blend_lam", 0.5)
    sc = T.title_scores(group, store, tc, **T._ctx_kw(tc, ctx))
    fb = fb_fn(group, store, fb_cfg, ctx)
    pop_rows = T._top(store.occurrences.astype("float64"), 2000)
    out = {}
    for e in group:
        tr = sc.get(e.example_id)
        t = T._rank_norm(tr[0], T.POOL) if tr is not None and tr[2] is not None else {}
        f = T._rank_norm(np.asarray([r for r in fb.get(e.example_id, []) if r >= 0], dtype=np.int64), T.POOL)
        w = lam
        if tc.get("lam_mode") == "sim" and tr is not None and tr[3] is not None:
            w = lam * min(max(float(tr[3]), 0.0), 1.0)
        m = {r: w * t.get(r, 0.0) + (1 - w) * f.get(r, 0.0) for r in set(t) | set(f)} if t else f
        order = sorted(m, key=lambda r: (-m[r], r))
        out[e.example_id] = distinct_rows(order + list(pop_rows), store, e, out_len(e, cfg.get("k_out", K_OUT)))
    return out


def _prompt_lists(examples, store, cfg, ctx, kind):
    """{example_id: (ranked rows, scores or None, branch)}. Matched titles: title-blend ranking
    (scores None: rank list); unmatched: CLAP+popularity rerank."""
    todo = [e for e in examples if e.prompt is not None]
    hit = [e for e in todo if kind[e.example_id] != "none"]
    miss = [e for e in todo if kind[e.example_id] == "none"]
    out = {}
    fb_fn, fb_cfg = _fallback(cfg)
    blend = cfg.get("title_blend", "clap")
    if blend not in ("clap", "fallback"):
        raise ValueError(f"unknown title_blend {blend!r}")
    title_fn = (lambda g, s, c, x: _blend_title_fallback(g, s, cfg, x, fb_fn, fb_cfg)) if blend == "fallback" \
        else T.title_clap
    for group, fn, c, name in ((hit, title_fn, _title_cfg(cfg), "title"),
                               (miss, fb_fn, fb_cfg, cfg.get("fallback", "adapter"))):
        if group:
            for eid, rows in fn(group, store, c, ctx).items():
                out[eid] = (rows, name)
    return out


def _rank_scores(n):
    """Linear rank-decay scores (1 .. 1/n) for lists that carry no native score."""
    return 1.0 - np.arange(n) / max(n, 1)


def stack(examples, store, cfg, ctx):
    k_out, how, ck = cfg.get("k_out", K_OUT), cfg.get("norm", "max"), cfg.get("cand_k", 500)
    _title_out_guard(store, cfg)
    kind = title_match_kind(examples, store, cfg, ctx)
    plists = _prompt_lists(examples, store, cfg, ctx, kind)
    parts = _seed_parts(examples, store, cfg, ctx)
    prox = cold.vector_proxies({eid: (p[1], p[2])
                                for eid, p in parts.items()}, ctx, cfg.get("bridge", {}))
    tsc = T.title_scores([e for e in examples if kind.get(e.example_id) in ("exact", "tfidf", "semantic")],
                         store, _title_cfg(cfg), ctx) if cfg.get("both_raw_title", True) else {}
    out, counts = {}, {}
    for e in examples:
        eid, total = e.example_id, {}
        sbranch = _seed_total(e, parts[eid], prox[eid], store, cfg, how, total)
        pl = plists.get(eid)
        pbranch = pl[1] if pl else "none"
        if pl and not total:
            out[eid] = distinct_rows(pl[0], store, e, out_len(e, k_out))   # prompt-only: the list as is
        elif pl:
            w = _weight(e, cfg)
            tr = tsc.get(eid)
            if tr is not None and tr[2] is not None:                       # raw title scores, as fuse2
                keep = [i for i, r in enumerate(tr[0]) if r not in parts[eid][2]][:ck]
                _add(total, tr[0][keep], tr[1][keep], w, how)
            else:
                rows = np.asarray([r for r in pl[0] if r not in parts[eid][2]][:ck], dtype=np.int64)
                _add(total, rows, _rank_scores(len(rows)), w, how)
        if eid not in out:
            order = sorted(total, key=lambda r: (-total[r], -store.occurrences[r], r))
            out[eid] = distinct_rows(order, store, e, out_len(e, k_out))
        if not out[eid]:
            out[eid] = pop.popular([e], store, {"k_out": k_out}, ctx)[eid]
            sbranch, pbranch = "popular", "popular"
        counts[(sbranch, pbranch)] = counts.get((sbranch, pbranch), 0) + 1
    print("stack-branches", {f"{a}/{b}": n for (a, b), n in sorted(counts.items())})
    return out
