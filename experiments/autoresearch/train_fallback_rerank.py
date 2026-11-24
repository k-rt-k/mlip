"""Train the learned text-fallback reranker (HistGradientBoostingClassifier) on TRAIN playlists only.

Examples: `n` sampled train playlists whose title is in `--buckets` (reranker titles, never the held-out
ones), cut into 5- and 20-seed examples like mpd-dev (`train_ltr.sample_examples`); prompt = normalised
title. Per playlist: CLAP text -> adapter -> top `candidate_k` search (no seed exclusion: prompt mode
knows no seeds) -> fixed-score top `cand` (`fallback_features.candidates`) -> features. Popularity and
co-occurrence are leave-own-playlist-out. Labels: candidate key in the example's hidden keys; candidates
sharing a seed key are dropped (the scorer drops seeds). Features are cached under
checkpoints/fallback-feats-<hash>/, the model goes to checkpoints/fallback-rerank-<hash>/. Usage:
  python -m experiments.autoresearch.train_fallback_rerank --adapter autoresearch/checkpoints/adapter-X
  ... --dry-run --n 200   # features + fit in memory, timing and peak memory, writes nothing
"""
import argparse
import json
import multiprocessing as mp
import pickle
import resource
import time

import numpy as np

from autoresearch.checkpoints import atomic_dir
from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import config_hash, git_state
from evaluation.catalog_store import load_catalog
from evaluation.run_context import RunContext
from evaluation.train_matrix import check_train_stamp, train_stamp
from experiments.autoresearch.methods import adapter
from experiments.autoresearch.methods.fallback_features import (
    ARTIST_TOP, COH_TOP, FEATURE_SETS, FEATURES, candidates, features, occ_vector)
from experiments.autoresearch.methods.ltr_features import train_data
from experiments.autoresearch.methods.title import normalize
from experiments.autoresearch.title_buckets import HELDOUT, bucket, parse_buckets
from experiments.autoresearch.train_ltr import precision_at5, sample_examples

_G: dict = {}   # fork-shared state for feature workers


def group_playlists(exs):
    """[(train row, prompt, [example indices])] in example order (examples of one row are adjacent)."""
    out = []
    for i, (r, _, _, t, _) in enumerate(exs):
        if out and out[-1][0] == r:
            out[-1][2].append(i)
        else:
            out.append((r, t, [i]))
    return out


def search_candidates(store, tr, pls, fcfg, batch=256):
    """Un-adapted CLAP text vectors and per-playlist candidate tuples (LOO occ), on one infer slot."""
    ad = adapter.load_checkpoint(fcfg["adapter"], store)
    ctx = RunContext(store)
    k = min(fcfg["candidate_k"], len(store.ids))
    cands = []
    with gpu_slot("infer", label="train_fallback_rerank"):
        texts = ctx.text_vectors([normalize(t) or t for _, t, _ in pls])
        for lo in range(0, len(pls), batch):
            sc, rows = ctx.ranker.search(adapter.apply_adapter(ad, texts[lo:lo + batch]), k)
            for (r, _, _), s, rr in zip(pls[lo:lo + batch], sc, rows):
                m = rr >= 0
                cands.append(candidates(s[m], rr[m], store, occ_vector(tr, r), fcfg["beta"], fcfg["cand"]))
    return texts, cands


def _work(i):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        tr, store, exs, pls, texts, cands, fcfg = (_G[k] for k in ("tr", "store", "exs", "pls", "texts",
                                                                    "cands", "fcfg"))
        row, _, ex_ids = pls[i]
        rows, _, z, sim, a_rank = cands[i]
        F = features(tr, store, texts[i], rows, z, sim, a_rank, beta=fcfg["beta"], drop=row,
                     artist_top=fcfg["artist_top"], coh_top=fcfg["coh_top"])
        keys = [store.keys[r] for r in rows]
        labels = []
        for e in ex_ids:
            seed_keys = {store.keys[s] for s in exs[e][2]}
            hidden = exs[e][4]
            y = np.fromiter((k in hidden for k in keys), bool, len(keys))
            keep = np.fromiter((k not in seed_keys for k in keys), bool, len(keys))
            labels.append((y, keep, len(hidden & set(keys)) / max(len(hidden), 1)))
        return rows, F, labels


def key_ids(store) -> np.ndarray:
    """Dense int id of each catalog row's recording key (for scorer-style dedupe)."""
    return np.unique(np.asarray(store.keys, dtype=object), return_inverse=True)[1].astype(np.int64)


def first_per_key(score, key, group) -> np.ndarray:
    """Mask keeping, per group, the best-scored row of each key (order as precision_at5)."""
    order = np.lexsort((-score, group))
    pair = group[order].astype(np.int64) * (int(key.max()) + 1) + key[order]
    first = np.zeros(len(score), bool)
    first[order[np.unique(pair, return_index=True)[1]]] = True
    return first


def adapter_overlap(ad_meta, buckets, allow=False) -> dict:
    """Refuse an adapter that trained on the reranker's titles (adapter features would be in-sample)
    unless `allow`; only warn when it did not hold out HELDOUT (the production adapter does not)."""
    excl = set(ad_meta["config"].get("exclude_buckets", []))
    out = {"adapter_exclude_buckets": sorted(excl), "adapter_excludes_train_buckets": set(buckets) <= excl,
           "adapter_excludes_heldout": HELDOUT <= excl}
    if not out["adapter_excludes_train_buckets"] and not allow:
        raise SystemExit(f"adapter excludes buckets {sorted(excl)}, not all training buckets "
                         f"{sorted(buckets)}; pass --allow-adapter-overlap to train anyway")
    if not out["adapter_excludes_heldout"]:
        print(f"WARNING: adapter does not exclude held-out buckets {sorted(HELDOUT)}", flush=True)
    return out


def compute_features(fcfg, workers, log=print):
    """Feature dict (see `fit` for the layout) for the sampled examples; raises on held-out leaks."""
    t0 = time.time()
    store = load_catalog("full")
    tr = train_data(store)
    exs = sample_examples(tr, store, fcfg["n"], fcfg["seed"], fcfg["min_len"], fcfg["seed_sizes"],
                          fcfg["seed_order"], title_buckets=frozenset(fcfg["buckets"]),
                          per_title_cap=fcfg.get("per_title_cap"))
    leaks = sum(bucket(e[3]) in HELDOUT for e in exs)
    if leaks:
        raise RuntimeError(f"{leaks} training examples have held-out title buckets")
    pls = group_playlists(exs)
    log(f"{len(exs)} examples / {len(pls)} playlists sampled ({time.time() - t0:.0f}s)")
    t1 = time.time()
    texts, cands = search_candidates(store, tr, pls, fcfg)
    log(f"candidates done ({time.time() - t1:.1f}s, {(time.time() - t1) / max(len(pls), 1) * 1e3:.1f} ms/playlist)")
    _G.update(tr=tr, store=store, exs=exs, pls=pls, texts=texts, cands=cands, fcfg=fcfg)
    t2, res = time.time(), []
    with mp.get_context("fork").Pool(workers) as pool:
        for j, r in enumerate(pool.imap(_work, range(len(pls)), chunksize=8)):
            res.append(r)
            if j % 2000 == 0:
                log(f"  features {j}/{len(pls)} ({time.time() - t0:.0f}s)")
    dt = time.time() - t2
    log(f"features done ({dt:.1f}s, {dt / max(len(pls), 1) * 1e3 * workers:.1f} worker-ms/playlist)")
    labels = [lab for _, _, labs in res for lab in labs]
    rows = np.concatenate([r[0] for r in res])
    return {"rows": rows, "key": key_ids(store)[rows], "F": np.concatenate([r[1] for r in res]),
            "pl_start": np.cumsum([0] + [len(r[0]) for r in res]),
            "ex_pl": np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(pls)]),
            "y": np.concatenate([lab[0] for lab in labels]), "keep": np.concatenate([lab[1] for lab in labels]),
            "recall": np.array([lab[2] for lab in labels]),
            "n_seeds": np.array([e[1] for e in exs], np.int32), "pl_row": np.array([e[0] for e in exs]),
            "ex_bucket": np.array([bucket(e[3]) for e in exs], np.int8)}, store


def build_features(fcfg, workers):
    """(features, train stamp, store): cached `compute_features` under checkpoints/fallback-feats-<hash>/ (as train_ltr.build_features)."""
    out = data_path("autoresearch", "checkpoints", f"fallback-feats-{config_hash(fcfg)}")
    if (out / "feats.npz").exists():
        print(f"features cached: {out / 'feats.npz'}", flush=True)
        stamp = json.loads((out / "config.json").read_text())["train_matrix_stamp"]
        store = load_catalog("full")
        check_train_stamp(stamp, store, str(out))
        with np.load(out / "feats.npz") as d:
            return {k: d[k] for k in d.files}, stamp, store
    d, store = compute_features(fcfg, workers, log=lambda s: print(s, flush=True))
    stamp = train_stamp(store)
    with atomic_dir(out) as tmp:
        np.savez(tmp / "feats.npz", **d)
        (tmp / "config.json").write_text(json.dumps({**fcfg, "train_matrix_stamp": stamp}, indent=1,
                                                    sort_keys=True))
    print(f"features saved: {out / 'feats.npz'} ({len(d['y'])} example-candidate rows)", flush=True)
    return d, stamp, store


def example_index(d):
    """(F row index, example id) for every example-candidate pair, aligned with d["y"] / d["keep"]."""
    sizes = np.diff(d["pl_start"])[d["ex_pl"]]
    group = np.repeat(np.arange(len(sizes)), sizes)
    within = np.arange(len(group)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    return d["pl_start"][d["ex_pl"]][group] + within, group


def example_titles(tr, d) -> np.ndarray:
    """Normalised title (as the prompt) of each example's train playlist."""
    titles = tr.idx.tm.titles
    return np.array([normalize(titles[r]) or titles[r] for r in d["pl_row"]], dtype=object)


def title_split(titles, val_frac, seed) -> np.ndarray:
    """Validation mask: every example of a seeded `val_frac` of the distinct titles. Prompt-only
    features are identical within a title, so a playlist-level split would reward memorising titles."""
    uniq = np.unique(titles)
    n_val = max(int(round(len(uniq) * val_frac)), 1)
    val_titles = np.random.default_rng(seed).choice(uniq, n_val, replace=False)
    return np.isin(titles, val_titles)


def fit(d, mcfg, titles, val_frac=0.1):
    """Fit on examples of non-validation titles (`title_split`); validation P@5 of the model vs the
    fixed order on the unseen titles. `titles`: normalised title per example (`example_titles`)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    idx, group = example_index(d)
    cols = [FEATURES.index(f) for f in FEATURE_SETS[mcfg["fset"]]]
    y, keep = d["y"], d["keep"]
    val_ex = title_split(titles, val_frac, mcfg["seed"])
    val = val_ex[group]
    rng = np.random.default_rng(mcfg["seed"])
    tr_mask = ~val & keep & (y | (rng.random(len(y)) < mcfg["neg_frac"]))
    model = HistGradientBoostingClassifier(
        max_iter=mcfg["iters"], learning_rate=mcfg["lr"], max_leaf_nodes=mcfg["leaves"],
        min_samples_leaf=mcfg["min_leaf"], l2_regularization=mcfg["l2"], early_stopping=False,
        random_state=mcfg["seed"])
    model.fit(d["F"][idx[tr_mask]][:, cols], y[tr_mask])
    vm = val & keep
    vs = model.predict_proba(d["F"][idx[vm]][:, cols])[:, 1]
    base = d["F"][idx[vm], FEATURES.index("base")].astype("float64")
    yv, gv, kv = y[vm], group[vm], d["key"][idx[vm]]
    p5 = {}
    for name, sc in (("val_p5", vs), ("val_p5_base", base)):   # scorer dedupes by recording key
        m = first_per_key(sc, kv, gv)
        p5[name] = precision_at5(sc[m], yv[m], gv[m])
    stats = {"train_rows": int(tr_mask.sum()), "pos_rate": float(y[~val & keep].mean()),
             "val_examples": int(len(np.unique(group[vm]))), "n_val_titles": int(len(np.unique(titles[val_ex]))),
             **p5,
             "cand_recall": float(d["recall"].mean()),
             "heldout_title_leaks": int(np.isin(d["ex_bucket"], sorted(HELDOUT)).sum())}
    return model, stats


def _peak_mb():
    return {w: resource.getrusage(getattr(resource, f"RUSAGE_{w.upper()}")).ru_maxrss / 1024
            for w in ("self", "children")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="adapter checkpoint dir relative to the data root")
    ap.add_argument("--buckets", type=parse_buckets, default=frozenset({2, 3}))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidate-k", type=int, default=20000)
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--cand", type=int, default=1000)
    ap.add_argument("--fset", choices=sorted(FEATURE_SETS), default="v1")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=100)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--neg-frac", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--per-title-cap", type=int, default=None,
                    help="at most K training playlists per normalised title (sampled before --n)")
    ap.add_argument("--allow-adapter-overlap", action="store_true",
                    help="train even if the adapter saw the training buckets' titles")
    ap.add_argument("--dry-run", action="store_true", help="build features and fit in memory; write nothing")
    a = ap.parse_args(argv)
    if not a.buckets or a.buckets & HELDOUT:
        raise SystemExit(f"--buckets must be non-empty and avoid the held-out buckets {sorted(HELDOUT)}")
    fcfg = {"adapter": a.adapter, "buckets": sorted(a.buckets), "n": a.n, "seed": a.seed, "min_len": 30,
            "seed_sizes": [5, 20], "seed_order": "first", "candidate_k": a.candidate_k, "beta": a.beta,
            "cand": a.cand, "artist_top": ARTIST_TOP, "coh_top": COH_TOP, "features": FEATURES,
            **({"per_title_cap": a.per_title_cap} if a.per_title_cap is not None else {})}
    mcfg = {"iters": a.iters, "lr": a.lr, "leaves": a.leaves, "min_leaf": a.min_leaf, "l2": a.l2,
            "neg_frac": a.neg_frac, "seed": a.seed, "fset": a.fset, "val_by": "title"}
    cfg = {"features": fcfg, "model": mcfg, "features_list": FEATURE_SETS[a.fset],
           **({"allow_adapter_overlap": True} if a.allow_adapter_overlap else {})}
    out = data_path("autoresearch", "checkpoints", f"fallback-rerank-{config_hash(cfg)}")
    if out.exists() and not a.dry_run:   # fail before any work; checkpoints are never overwritten
        raise FileExistsError(f"{out} exists")
    overlap = adapter_overlap(json.loads((data_path(a.adapter) / "meta.json").read_text()), a.buckets,
                              a.allow_adapter_overlap)
    git = git_state(".")
    t0 = time.time()
    if a.dry_run:
        d, store = compute_features(fcfg, a.workers, log=lambda s: print(s, flush=True))
        stamp = None
    else:
        d, stamp, store = build_features(fcfg, a.workers)
    titles = example_titles(train_data(store), d)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(a.threads):
        t1 = time.time()
        model, stats = fit(d, mcfg, titles)
    stats.update(n_examples=int(len(d["ex_pl"])), n_playlists=int(len(d["pl_start"]) - 1),
                 **overlap)
    print(f"{stats} (fit {time.time() - t1:.0f}s)", flush=True)
    if stats["heldout_title_leaks"]:
        raise RuntimeError(f"{stats['heldout_title_leaks']} held-out titles among training examples")
    if a.dry_run:
        print(f"dry run: {time.time() - t0:.0f}s total, {len(d['y'])} example-candidate rows, "
              f"peak RSS MB {_peak_mb()}; nothing written", flush=True)
        return
    meta = {"config": cfg, "adapter_checkpoint": a.adapter, "train_matrix_stamp": stamp, "git": git,
            "stats": stats}
    with atomic_dir(out) as tmp:
        with open(tmp / "model.pkl", "wb") as f:
            pickle.dump(model, f)
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"checkpoint: {out.relative_to(data_path())}", flush=True)


if __name__ == "__main__":
    main()
