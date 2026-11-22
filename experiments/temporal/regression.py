"""Logistic regression of hit@50 on release era with popularity / seed-era controls (encoder-gap control).

Era dummies stay 0/1 (reference <=2009) so exp(coef) is an odds ratio. Popularity (field "log_occ") enters
per `pop`: "linear" (z-scored log1p occurrences), "decile" (dummies of sample deciles), "spline" (cubic
B-spline, 5 knots) or "none" (era only, unadjusted). Mild L2 (C=10). Not fitted unless every era level in
the model has >= MIN_ERA_HITS hits. CIs: group-bootstrap refits (features are fixed once on the full sample).
"""
import numpy as np

REG_BOOT = 200
REG_C = 10.0
MIN_ERA_HITS = 10
REF = "<=2009"


def era_hits(recs, col, eras) -> dict:
    return {e: int(sum(r["hit50"] for r in recs if r[col] == e)) for e in eras}


def pop_features(x, pop) -> tuple[np.ndarray, list[str]]:
    """Popularity design columns for log1p occurrences `x`."""
    x = np.asarray(x, "float64")
    if pop == "none":
        return np.zeros((len(x), 0)), []
    if pop == "linear":
        return ((x - x.mean()) / (x.std() or 1.0)).reshape(-1, 1), ["log1p_occ"]
    if pop == "decile":
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
        b = np.searchsorted(edges, x, side="right")
        levels = sorted(set(b.tolist()))[1:]
        return np.array([[float(v == lv) for lv in levels] for v in b]).reshape(len(x), len(levels)), \
            [f"pop_decile={lv}" for lv in levels]
    if pop == "spline":
        from sklearn.preprocessing import SplineTransformer
        f = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit_transform(x.reshape(-1, 1))
        return f, [f"pop_spline{j}" for j in range(f.shape[1])]
    raise ValueError(pop)


def logit(recs, col, eras, extra: dict[str, str], *, pop="linear", n_boot=REG_BOOT, seed=0) -> dict:
    """`extra` maps feature name -> record field (a "log_occ" entry is replaced by the `pop` design).
    Returns coef / odds ratios with CIs, or a note when an era cell has too few hits."""
    from sklearn.linear_model import LogisticRegression
    eras = [e for e in eras if any(r[col] == e for r in recs)]
    recs = [r for r in recs if r[col] in eras]
    hits = era_hits(recs, col, eras)
    base = {"n": len(recs), "hits": int(sum(hits.values())), "era_hits": hits}
    if REF not in eras or min(hits.values(), default=0) < MIN_ERA_HITS:
        return {**base, "note": f"not fitted: an era cell has fewer than {MIN_ERA_HITS} hits"}
    levels = [e for e in eras if e != REF]
    other = {n: f for n, f in extra.items() if f != "log_occ"}
    P, pnames = pop_features([r["log_occ"] for r in recs], pop) if "log_occ" in extra.values() else (np.zeros((len(recs), 0)), [])
    X = np.hstack([np.array([[float(r[col] == e) for e in levels] + [float(r[f]) for f in other.values()]
                             for r in recs]).reshape(len(recs), len(levels) + len(other)), P])
    names = [f"era={e}" for e in levels] + list(other) + pnames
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
    return {**base, "pop": pop, "n_groups": len(labels), "n_boot": len(boots), "C": REG_C, "dropped_constant": dropped,
            "coef": out, "odds_ratio": odds}
