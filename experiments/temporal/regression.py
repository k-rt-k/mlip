"""Logistic regression of hit@50 on release era with popularity / seed-era controls (encoder-gap control).

Era dummies stay 0/1 (reference <=2009) so exp(coef) is an odds ratio; continuous log1p(occurrences) is
z-scored. Mild L2 (C=10). Not fitted unless every era level in the model has >= MIN_ERA_HITS hits.
CIs: group-bootstrap refits.
"""
import numpy as np

REG_BOOT = 200
REG_C = 10.0
MIN_ERA_HITS = 10
REF = "<=2009"


def era_hits(recs, col, eras) -> dict:
    return {e: int(sum(r["hit50"] for r in recs if r[col] == e)) for e in eras}


def logit(recs, col, eras, extra: dict[str, str], *, n_boot=REG_BOOT, seed=0) -> dict:
    """`extra` maps feature name -> record field ("log_occ" is z-scored). Returns coef / odds ratios with CIs,
    or a note when an era cell has too few hits or a feature is constant."""
    from sklearn.linear_model import LogisticRegression
    eras = [e for e in eras if any(r[col] == e for r in recs)]
    recs = [r for r in recs if r[col] in eras]
    hits = era_hits(recs, col, eras)
    base = {"n": len(recs), "hits": int(sum(hits.values())), "era_hits": hits}
    if REF not in eras or min(hits.values(), default=0) < MIN_ERA_HITS:
        return {**base, "note": f"not fitted: an era cell has fewer than {MIN_ERA_HITS} hits"}
    levels = [e for e in eras if e != REF]
    X = np.array([[float(r[col] == e) for e in levels] + [float(r[f]) for f in extra.values()] for r in recs])
    names = [f"era={e}" for e in levels] + list(extra)
    for j, f in enumerate(extra.values(), start=len(levels)):
        if f == "log_occ":
            X[:, j] = (X[:, j] - X[:, j].mean()) / (X[:, j].std() or 1.0)
    keep = [j for j in range(X.shape[1]) if X[:, j].std() > 0]
    dropped = [names[j] for j in range(len(names)) if j not in keep]
    X, names = X[:, keep], [names[j] for j in keep]
    y = np.array([r["hit50"] for r in recs])
    fit = lambda Xs, ys: LogisticRegression(C=REG_C, max_iter=2000).fit(Xs, ys).coef_[0]
    coef = fit(X, y)
    groups = np.array([str(r["group"]) for r in recs])
    labels = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in labels}
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        rows = np.concatenate([idx[g] for g in rng.choice(labels, len(labels))])
        if len(set(y[rows])) == 2:
            boots.append(fit(X[rows], y[rows]))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    out = {n: {"mean": float(c), "lo": float(a), "hi": float(b)} for n, c, a, b in zip(names, coef, lo, hi)}
    odds = {n: {k: float(np.exp(v)) for k, v in out[n].items()} for n in names if n.startswith("era=")}
    return {**base, "n_groups": len(labels), "n_boot": len(boots), "C": REG_C, "dropped_constant": dropped,
            "coef": out, "odds_ratio": odds}
