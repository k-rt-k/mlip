"""Fuse the wave-2 winners: RP3beta + playlist-kNN + title_match.

fuse2 sources (cfg flags): RP3beta always (weight 1, beta/rho); playlist-kNN if `v` > 0
(K, p, weight v); title if `w5`/`w20`/`w` > 0 and the example has a usable title (weight per
n_seeds slice). norm = 'rrf' (1/(60+rank)) or 'max'. Missing sources degrade to the rest.
`rp3_title`, `rp3_pknn` and `rp3_pknn_title` just pick which sources are on.
"""
import numpy as np

from experiments.autoresearch.methods.baselines import K_OUT, distinct_rows, out_len, seed_rows
from experiments.autoresearch.methods.cf import _ordered_seeds, pknn_scores, rp3_scores
from experiments.autoresearch.methods.cooc import _top
from experiments.autoresearch.methods.fuse import _norm, _weight
from experiments.autoresearch.methods.title import title_scores


def _add(total, rows, scores, w, how):
    for r, v in zip(rows, _norm(scores, how)):
        total[int(r)] = total.get(int(r), 0.0) + w * float(v)


def _fuse(examples, store, cfg, use_pknn, use_title):
    k_out, ck, how = cfg.get("k_out", K_OUT), cfg.get("cand_k", 500), cfg.get("norm", "rrf")
    tsc = title_scores(examples, store, cfg) if use_title else {}
    out = {}
    for e in examples:
        s, total = _ordered_seeds(e, store), {}
        for on, fn, w in (
            (True, lambda: rp3_scores(store, s, cfg.get("beta", 0.1), cfg.get("rho", 0.0)), 1.0),
            (use_pknn, lambda: pknn_scores(store, s, cfg.get("K", 2000), cfg.get("p", 2), cfg.get("rho", 0.0)),
             cfg.get("v", 0.5)),
        ):
            sc = fn() if on and len(s) else None
            if sc is not None:
                rows = _top(sc, store, ck)
                _add(total, rows, sc[rows], w, how)
        tr = tsc.get(e.example_id)
        if tr is not None and tr[2] is not None:
            seeds = seed_rows(e, store)
            keep = [i for i, r in enumerate(tr[0]) if r not in seeds][:ck]
            _add(total, tr[0][keep], tr[1][keep], _weight(e, cfg) if total else 1.0, how)
        order = sorted(total, key=lambda r: (-total[r], -store.occurrences[r], r))
        out[e.example_id] = distinct_rows(order, store, e, out_len(e, k_out))
    return out


def rp3_title(examples, store, cfg, ctx):
    return _fuse(examples, store, cfg, False, True)


def rp3_pknn(examples, store, cfg, ctx):
    return _fuse(examples, store, cfg, True, False)


def rp3_pknn_title(examples, store, cfg, ctx):
    return _fuse(examples, store, cfg, True, True)
