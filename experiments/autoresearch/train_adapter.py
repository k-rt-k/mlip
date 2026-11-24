"""Train a CLAP text -> audio-centroid adapter on MPD train-playlist titles (frozen embeddings).

Pairs: a seeded sample of <= n train playlists with a usable title (load_train_matrix only). Target =
normalised mean of the playlist's `store.vectors`; playlists sharing a normalised title are merged
(targets averaged, weight = count). Input = CLAP text vector of the normalised title. 5% of unique
titles are held out for early stopping. Model: q = normalise(W t + b [+ MLP(t)]), W init identity,
MLP last layer init zero; loss InfoNCE over in-batch targets (or 1 - cosine). Checkpoint:
checkpoints/adapter-<config hash>/ with weights.npz and meta.json (config, train-matrix stamp, git sha),
written once (tmp dir + rename; an existing directory is refused).
Usage: python -m experiments.autoresearch.train_adapter --arch linear --loss infonce --temp 0.05
"""
import argparse
import json
import time

import numpy as np
import scipy.sparse as sp

from autoresearch.checkpoints import atomic_dir
from autoresearch.gpu_lock import gpu_slot
from autoresearch.paths import data_path
from autoresearch.provenance import config_hash, git_state, seed_everything
from autoresearch.text_cache import CLAP_REVISION, TextEncoder
from evaluation.catalog_store import load_catalog
from evaluation.mpd_split import _title_ok
from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.methods.title import normalize
from experiments.autoresearch.title_buckets import in_buckets, parse_buckets
from experiments.autoresearch.train_ltr import train_stamp


def title_pairs(tm, vectors, n, seed, chunk=20000, exclude=frozenset()):
    """(unique normalised titles, targets (U x D, normalised), counts) for <= n sampled train rows.
    Rows whose title bucket is in `exclude` are dropped before sampling."""
    ok = np.flatnonzero(tm.X.getnnz(axis=1) > 0)
    ok = np.array([r for r in ok if _title_ok(tm.titles[r]) and normalize(tm.titles[r])])
    if exclude:
        ok = np.array([r for r in ok if not in_buckets(tm.titles[r], exclude)], dtype=int)
    rows = np.sort(np.random.default_rng(seed).choice(ok, min(n, len(ok)), replace=False))
    cents = np.zeros((len(rows), vectors.shape[1]), "float64")
    for lo in range(0, len(rows), chunk):
        sub = tm.X[rows[lo:lo + chunk]]
        cents[lo:lo + chunk] = sub @ vectors
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    uniq, inv = np.unique(np.array([normalize(tm.titles[r]) for r in rows], dtype=object),
                          return_inverse=True)
    G = sp.csr_matrix((np.ones(len(rows)), (inv, np.arange(len(rows)))), shape=(len(uniq), len(rows)))
    tgt = G @ cents
    tgt /= np.maximum(np.linalg.norm(tgt, axis=1, keepdims=True), 1e-12)
    return list(uniq), tgt.astype("float32"), np.bincount(inv, minlength=len(uniq))


def loss_weights(counts, scheme):
    w = {"count": counts.astype("float64"), "log": np.log1p(counts), "none": np.ones(len(counts))}[scheme]
    return (w / w.mean()).astype("float32")


def build_model(arch, dim, hidden):
    import torch
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(dim, dim)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(dim))
                self.lin.bias.zero_()
            self.mlp = None
            if arch == "mlp":
                self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
                nn.init.zeros_(self.mlp[2].weight)
                nn.init.zeros_(self.mlp[2].bias)

        def forward(self, t):
            q = self.lin(t) + (self.mlp(t) if self.mlp is not None else 0)
            return nn.functional.normalize(q, dim=1)

    return Adapter()


def batch_loss(model, t, y, w, cfg):
    import torch
    q = model(t)
    if cfg["loss"] == "cos":
        per = 1 - (q * y).sum(1)
    else:
        per = torch.nn.functional.cross_entropy(q @ y.T / cfg["temp"], torch.arange(len(q), device=q.device),
                                                reduction="none")
    return (per * w).sum() / w.sum()


def fit(T, Y, W, tr, va, cfg, device):
    """Adam on shuffled train titles; keep the epoch with the lowest validation loss."""
    import torch
    seed_everything(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    model = build_model(cfg["arch"], T.shape[1], cfg["hidden"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    T, Y, W = (torch.from_numpy(a).to(device) for a in (T, Y, W))
    g = torch.Generator().manual_seed(cfg["seed"])
    bs, best, bad, hist = cfg["batch"], (float("inf"), None, -1), 0, []

    def val_loss():
        model.eval()
        with torch.no_grad():
            tot = sum(float(batch_loss(model, T[i], Y[i], W[i], cfg)) * float(W[i].sum())
                      for i in (va_t[s:s + bs] for s in range(0, len(va_t), bs)))
        model.train()
        return tot / float(W[va_t].sum())

    va_t = torch.from_numpy(va).to(device)
    tr_t = torch.from_numpy(tr)
    hist.append(val_loss())
    for ep in range(cfg["epochs"]):
        perm = tr_t[torch.randperm(len(tr_t), generator=g)].to(device)
        for s in range(0, len(perm) - bs + 1, bs):
            i = perm[s:s + bs]
            opt.zero_grad()
            batch_loss(model, T[i], Y[i], W[i], cfg).backward()
            opt.step()
        v = val_loss()
        hist.append(v)
        print(f"  epoch {ep + 1}: val {v:.4f}", flush=True)
        if v < best[0]:
            best = (v, {k: x.detach().cpu().numpy().copy() for k, x in model.state_dict().items()}, ep + 1)
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    return best, hist


def val_cosine(state, arch, T, Y, W):
    """Weighted mean cosine(adapter(t), target) on held-out titles (identity map = raw CLAP)."""
    from experiments.autoresearch.methods.adapter import apply_adapter
    q = apply_adapter({**state, "arch": arch}, T) if state is not None else T
    return float(((q * Y).sum(1) * W).sum() / W.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--loss", choices=["infonce", "cos"], default="infonce")
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--weight", choices=["count", "log", "none"], default="count")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--exclude-buckets", type=parse_buckets, default=frozenset(),
                    help="comma-separated title buckets (0-9) to hold out of training")
    a = ap.parse_args(argv)
    cfg = {"n": a.n, "seed": a.seed, "val_frac": 0.05, "arch": a.arch, "hidden": a.hidden if a.arch == "mlp" else 0,
           "loss": a.loss, "temp": a.temp if a.loss == "infonce" else 0, "weight": a.weight, "lr": a.lr,
           "batch": a.batch, "epochs": a.epochs, "patience": a.patience, "text": "normalized",
           "clap_revision": CLAP_REVISION}
    if a.exclude_buckets:   # only when set, so existing checkpoint hashes are unchanged
        cfg["exclude_buckets"] = sorted(a.exclude_buckets)
    out = data_path("autoresearch", "checkpoints", f"adapter-{config_hash(cfg)}")
    if out.exists():   # fail before training; checkpoints are never overwritten
        raise FileExistsError(f"{out} exists")
    git = git_state(".")
    t0 = time.time()
    store = load_catalog("full")
    tm = load_train_matrix(store.ids)
    titles, Y, counts = title_pairs(tm, store.vectors, cfg["n"], cfg["seed"], exclude=a.exclude_buckets)
    W = loss_weights(counts, cfg["weight"])
    perm = np.random.default_rng(cfg["seed"]).permutation(len(titles))
    nv = int(round(len(titles) * cfg["val_frac"]))
    va, tr = np.sort(perm[:nv]), np.sort(perm[nv:])
    print(f"{len(titles)} unique titles ({int(counts.sum())} playlists), {nv} held out ({time.time() - t0:.0f}s)",
          flush=True)
    with gpu_slot("train", label="train_adapter"):
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        T = TextEncoder(revision=CLAP_REVISION).encode(titles)
        print(f"text encoded ({time.time() - t0:.0f}s)", flush=True)
        (vloss, state, ep), hist = fit(T, Y, W, tr, va, cfg, device)
    state = {k.replace(".", "_"): v for k, v in state.items()}
    leaks = sum(in_buckets(t, a.exclude_buckets) for t in titles)
    stats = {"n_titles": len(titles), "excluded_title_leaks": leaks,
             "n_playlists": int(counts.sum()), "n_val": nv, "best_epoch": ep,
             "val_loss": vloss, "val_loss_hist": hist,
             "val_cos_identity": val_cosine(None, a.arch, T[va], Y[va], W[va]),
             "val_cos": val_cosine(state, a.arch, T[va], Y[va], W[va])}
    print(stats, flush=True)
    meta = {"config": cfg, "train_matrix_stamp": train_stamp(store), "git": git, "stats": stats}
    with atomic_dir(out) as tmp:   # never overwrites an existing checkpoint
        np.savez(tmp / "weights.npz", **state)
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"checkpoint: {out.relative_to(data_path())} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
