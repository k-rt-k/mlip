"""Train the ltr reranker (one HistGradientBoostingClassifier per mode) on TRAIN playlists only.

Examples: `n` sampled train playlists (seeded), eligible and cut into 5- and 20-seed examples exactly
like mpd-dev (`mpd_split._examples`; see `sample_examples`), prompt = title.
Features are leave-own-playlist-out (`ltr_features`, drop=row). Features are cached per feature config
under checkpoints/ltr-feats-<hash>/; the model goes to checkpoints/ltr-<hash>/ with its config, the
train-matrix stamp and the git sha. Usage:
  python -m experiments.autoresearch.train_ltr --n 20000 --iters 300 --lr 0.1 --leaves 63
"""
import argparse
import json
import multiprocessing as mp
import pickle
import time

import numpy as np

from autoresearch.checkpoints import atomic_dir
from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import config_hash, git_state
from evaluation.catalog_store import load_catalog
from evaluation.mpd_playlists import iter_train_playlists
from evaluation.mpd_split import _eligible, _examples, _title_ok
from evaluation.run_context import RunContext
from evaluation.train_matrix import STAMP_KEYS, _ids_sha, cache_stamp, check_train_stamp, train_stamp  # noqa: F401
from experiments.autoresearch.methods.baselines import centroid
from experiments.autoresearch.methods.ltr_features import (
    DEFAULTS, FEATURE_SETS, FEATURES, MODE_SOURCES, add_relative, example_features, train_data)
from experiments.autoresearch.methods.title import normalize
from experiments.autoresearch.title_buckets import in_buckets

MODES = ("seeds", "both", "prompt")
_G: dict = {}   # fork-shared state for feature workers


# moved to evaluation.train_matrix (serving preloads them); re-exported for existing importers
def eligible_rows(tr, min_len, order="first", title_buckets=None) -> np.ndarray:
    """Train rows long enough with a usable title; with `title_buckets`, only titles in those buckets."""
    titles = tr.idx.tm.titles
    ok = np.flatnonzero(tr.X.getnnz(axis=1) >= (min_len if order == "random" else 25))
    rows = np.array([r for r in ok if _title_ok(titles[r])
                     and (title_buckets is None or in_buckets(titles[r], title_buckets))], dtype=np.int64)
    if not len(rows):
        raise ValueError(f"no eligible train playlists (min_len={min_len}, order={order}, title_buckets={title_buckets})")
    return rows


def cap_per_title(rows, titles, cap, seed) -> np.ndarray:
    """Sorted `rows` keeping at most `cap` (seeded random) per normalised title."""
    seen: dict = {}
    keep = []
    for r in np.asarray(rows)[np.random.default_rng(seed).permutation(len(rows))]:
        t = normalize(titles[r]) or titles[r]
        if seen.get(t, 0) < cap:
            seen[t] = seen.get(t, 0) + 1
            keep.append(r)
    return np.sort(np.array(keep, dtype=np.int64))


def sample_examples(tr, store, n, seed, min_len, seed_sizes, order="first", title_buckets=None,
                    per_title_cap=None):
    """[(row, n_seeds, seed rows, title, hidden keys)] for n sampled eligible train rows.

    order="first": one pass of `iter_train_playlists` and `mpd_split._examples`, so seeds are the
    first n covered tracks exactly as in mpd-dev (one example per seed size). order="random": a
    random n_seeds of the matrix row (row order is not kept), one seed size per playlist.
    title_buckets: sample only rows whose title is in these buckets (None: all, as before).
    per_title_cap: keep at most this many eligible rows per normalised title before sampling n."""
    rng = np.random.default_rng(seed)
    titles = tr.idx.tm.titles
    ok = eligible_rows(tr, min_len, order, title_buckets)
    if per_title_cap is not None:   # own RNG stream, so the uncapped sample is unchanged
        ok = cap_per_title(ok, titles, per_title_cap, [seed, 1])
    rows = np.sort(rng.choice(ok, min(n, len(ok)), replace=False))
    out = []
    if order == "random":
        for r in rows:
            k = int(rng.choice(seed_sizes))
            seeds = np.sort(rng.choice(tr.own(int(r)), k, replace=False))
            own = {store.keys[c] for c in tr.own(int(r))}
            out.append((int(r), k, seeds, titles[r], frozenset(own - {store.keys[s] for s in seeds})))
        return out
    row_of_pid = {int(tr.idx.tm.pids[r]): int(r) for r in rows}
    ids = set(store.ids)
    key_of = dict(zip(store.ids, store.keys))
    for p in iter_train_playlists():
        r = row_of_pid.get(p.pid)
        if r is None or not _eligible(p, ids, min_len, 25):
            continue
        for e in _examples(p, "train", ids, key_of, tuple(seed_sizes)):
            seeds = np.array(sorted(store.row_of[i] for i in e.seed_ids), dtype=np.int64)
            out.append((r, e.meta["n_seeds"], seeds, e.prompt, e.hidden_keys))
    return sorted(out, key=lambda e: (e[0], e[1]))


def _seed_centroid(store, seeds):
    """Mirror of ctx.seed_vectors for MPD: first catalog row per distinct recording key."""
    first = {}
    for s in seeds:
        first.setdefault(store.keys[s], s)
    return centroid(store.vectors[list(first.values())])


def clap_lists(store, exs, k, batch=512):
    """CLAP centroid / text vectors and top-k lists (seeds excluded), on one GPU infer slot."""
    ctx = RunContext(store)
    cents = [_seed_centroid(store, s) for _, _, s, _, _ in exs]
    with gpu_slot("infer", label="train_ltr"):
        texts = ctx.text_vectors([e[3] for e in exs])
        c_rows, t_rows = [], []
        for i in range(0, len(exs), batch):
            ex = [set(int(x) for x in e[2]) for e in exs[i:i + batch]]
            c_rows += list(ctx.ranker.search(np.stack(cents[i:i + batch]), k, exclude=ex)[1])
            t_rows += list(ctx.ranker.search(texts[i:i + batch], k, exclude=ex)[1])
    return cents, texts, c_rows, t_rows


def _work(i):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        tr, store, exs, cl, fcfg = _G["tr"], _G["store"], _G["exs"], _G["clap"], _G["fcfg"]
        r, k, seeds, t, hidden = exs[i]
        rows, F, src = example_features(tr, store, seeds, t, k, cl[0][i], cl[1][i], cl[2][i], cl[3][i],
                                        fcfg, drop=r)
        y = np.fromiter((store.keys[x] in hidden for x in rows), bool, len(rows))
        return rows, F, src, y


def build_features(fcfg, workers):
    out = data_path("autoresearch", "checkpoints", f"ltr-feats-{config_hash(fcfg)}")
    path = out / "feats.npz"
    if path.exists():
        print(f"features cached: {path}", flush=True)
        d = np.load(path)
        return {k: d[k] for k in d.files}, out
    t0 = time.time()
    store = load_catalog("full")
    tr = train_data(store)
    exs = sample_examples(tr, store, fcfg["n"], fcfg["seed"], fcfg["min_len"], fcfg["seed_sizes"],
                          fcfg["seed_order"])
    print(f"{len(exs)} examples sampled ({time.time() - t0:.0f}s)", flush=True)
    clap = clap_lists(store, exs, fcfg["clap_k"])
    print(f"CLAP lists done ({time.time() - t0:.0f}s)", flush=True)
    _G.update(tr=tr, store=store, exs=exs, clap=clap, fcfg=fcfg)
    res = []
    with mp.get_context("fork").Pool(workers) as pool:
        for j, r in enumerate(pool.imap(_work, range(len(exs)), chunksize=16)):
            res.append(r)
            if j % 2000 == 0:
                print(f"  features {j}/{len(exs)} ({time.time() - t0:.0f}s)", flush=True)
    d = {"rows": np.concatenate([r[0] for r in res]), "F": np.concatenate([r[1] for r in res]),
         "src": np.concatenate([r[2] for r in res]), "y": np.concatenate([r[3] for r in res]),
         "group": np.concatenate([np.full(len(r[0]), i, np.int32) for i, r in enumerate(res)]),
         "n_seeds": np.array([e[1] for e in exs], np.int32), "pl_row": np.array([e[0] for e in exs])}
    with atomic_dir(out) as tmp:
        np.savez(tmp / "feats.npz", **d)
        (tmp / "config.json").write_text(json.dumps({**fcfg, "train_matrix_stamp": train_stamp(store)},
                                                    indent=1, sort_keys=True))
    print(f"features saved: {path} ({time.time() - t0:.0f}s, {len(d['y'])} rows)", flush=True)
    return d, out


def precision_at5(score, y, group) -> float:
    """Mean over groups of hits in the top 5 candidates by score (ties to the earlier candidate)."""
    order = np.lexsort((-score, group))
    g, y = group[order], y[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    pos = np.arange(len(g)) - np.repeat(starts, np.diff(np.r_[starts, len(g)]))
    hits = np.bincount(g[pos < 5], weights=y[pos < 5], minlength=g.max() + 1)
    return float(hits[np.unique(g)].mean() / 5)


def fit_mode(d, mode, mcfg, val_frac=0.1):
    """Fit on the first (1 - val_frac) of examples; report validation P@5 vs a single-feature rank."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    keep = (d["src"] & MODE_SOURCES[mode]) > 0
    names = FEATURE_SETS[mcfg["fset"]][mode]
    cols = [FEATURES.index(f) for f in names]
    y, g = d["y"][keep], d["group"][keep]
    F = d["F"][keep]
    if mcfg.get("fset", 1) != 1:   # relative columns over the mode's own candidates (as mode_view)
        add_relative(F, np.flatnonzero(np.r_[True, g[1:] != g[:-1]]))
    X = F[:, cols]
    n_groups = int(d["group"].max()) + 1
    val = g >= int(n_groups * (1 - val_frac))
    rng = np.random.default_rng(mcfg["seed"])
    tr_mask = ~val & (y | (rng.random(len(y)) < mcfg["neg_frac"]))
    model = HistGradientBoostingClassifier(
        max_iter=mcfg["iters"], learning_rate=mcfg["lr"], max_leaf_nodes=mcfg["leaves"],
        min_samples_leaf=mcfg["min_leaf"], l2_regularization=mcfg["l2"], early_stopping=False,
        random_state=mcfg["seed"])
    model.fit(X[tr_mask], y[tr_mask])
    vs = model.predict_proba(X[val])[:, 1]
    base_f = {"seeds": "knn", "prompt": "title", "both": "knn"}[mode]
    base = np.nan_to_num(X[val][:, names.index(base_f)], nan=-1.0)
    stats = {"train_rows": int(tr_mask.sum()), "pos_rate": float(y[~val].mean()),
             "val_p5": precision_at5(vs, y[val], g[val]), "val_p5_base": precision_at5(base, y[val], g[val])}
    return model, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=100)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--neg-frac", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed-order", choices=["first", "random"], default="first")
    ap.add_argument("--fset", type=int, default=1, help="feature set (ltr_features.FEATURE_SETS)")
    ap.add_argument("--modes", default=",".join(MODES))
    a = ap.parse_args(argv)
    fcfg = {**DEFAULTS, "n": a.n, "seed": a.seed, "min_len": 30, "seed_sizes": [5, 20],
            "seed_order": a.seed_order}
    mcfg = {"iters": a.iters, "lr": a.lr, "leaves": a.leaves, "min_leaf": a.min_leaf, "l2": a.l2,
            "neg_frac": a.neg_frac, "seed": a.seed, **({"fset": a.fset, "rel_scope": "mode"} if a.fset != 1 else {})}
    fcfg.update({"fset": a.fset} if a.fset != 1 else {})   # fset 1 keeps the original hashes
    cfg = {"features": fcfg, "model": mcfg, "features_list": FEATURES if a.fset != 1 else FEATURES[:15]}
    if data_path("autoresearch", "checkpoints", f"ltr-{config_hash(cfg)}").exists():
        raise FileExistsError(f"ltr-{config_hash(cfg)} exists; checkpoints are never overwritten")
    git = git_state(".")
    d, fdir = build_features(fcfg, a.workers)
    stamp = json.loads((fdir / "config.json").read_text())["train_matrix_stamp"]
    from threadpoolctl import threadpool_limits
    models, stats = {}, {}
    with threadpool_limits(a.threads):
        for mode in a.modes.split(","):
            t0 = time.time()
            models[mode], stats[mode] = fit_mode(d, mode, mcfg)
            print(f"{mode}: {stats[mode]} ({time.time() - t0:.0f}s)", flush=True)
    out = data_path("autoresearch", "checkpoints", f"ltr-{config_hash(cfg)}")
    meta = {"config": cfg, "train_matrix_stamp": stamp, "git": git, "stats": stats,
            "mode_features": {m: FEATURE_SETS[a.fset][m] for m in models}}
    with atomic_dir(out) as tmp:
        with open(tmp / "models.pkl", "wb") as f:
            pickle.dump(models, f)
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"checkpoint: {out.relative_to(data_path())}", flush=True)


if __name__ == "__main__":
    main()
