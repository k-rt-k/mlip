"""Fixed scorer for the autoresearch loop: per-example metrics, guardrails and group bootstrap CIs.

Do not change scoring semantics without re-baselining: every leaderboard row depends on it.
"""
import numpy as np

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.metrics import calculate_all_metrics

OBSCURE_THRESHOLD = 10
TOP = 5
KS = (5, 50)
KEEP = ("precision@5", "hit_rate@5", "ndcg@5", "recall@50")
GUARDRAILS = ("pop_median@5", "pop_p10@5", "obscure_share@5", "artist_unique@5")
META_FIELDS = ("n_seeds", "group")   # non-metric fields carried in per-example records


def _ranked(rows, store: CatalogStore, ex: Example, k=None) -> list[tuple[str, int]]:
    """(key, first row) in rank order: padding (-1) skipped, seed keys dropped, keys de-duplicated."""
    seen, out = set(ex.seed_keys), []
    for r in rows:
        r = int(r)
        if r < 0:
            continue
        key = store.keys[r]
        if key in seen:
            continue
        seen.add(key)
        out.append((key, r))
        if k is not None and len(out) == k:
            break
    return out


def ranked_keys(rows, store: CatalogStore, ex: Example, k=None) -> list[str]:
    """Recording keys exactly as scored (seed keys dropped, duplicates collapsed)."""
    return [key for key, _ in _ranked(rows, store, ex, k)]


def _guardrails(top_rows, store: CatalogStore) -> dict:
    """Guardrails over the returned, de-duplicated, non-seed top-5 items (m = len(top_rows) <= 5):

    pop_median@5 / pop_p10@5   median / 10th percentile (linear) of catalog `occurrences`;
    obscure_share@5            share of the m items with occurrences < OBSCURE_THRESHOLD;
    artist_unique@5            distinct artists / m.
    With m = 0 every guardrail is None and the example is left out of guardrail means.
    """
    if not top_rows:
        return dict.fromkeys(GUARDRAILS)
    occ = store.occurrences[top_rows].astype("float64")
    return {"pop_median@5": float(np.median(occ)),
            "pop_p10@5": float(np.percentile(occ, 10)),
            "obscure_share@5": float(np.mean(occ < OBSCURE_THRESHOLD)),
            "artist_unique@5": len({store.artists[r] for r in top_rows}) / len(top_rows)}


def score_example(rows, store: CatalogStore, ex: Example, ks=KS) -> dict:
    """Metrics for one ranked row list. Lists shorter than max(ks) are padded with misses.

    Relevant set = hidden keys minus seed keys: a seed is never predicted, so it cannot count."""
    ranked = _ranked(rows, store, ex, max(ks))
    keys = [k for k, _ in ranked]
    padded = keys + [None] * (max(ks) - len(keys))   # None never matches a hidden key
    m = calculate_all_metrics(padded, set(ex.hidden_keys) - set(ex.seed_keys), k=list(ks))
    out = {name: float(m[name]) for name in KEEP}
    out.update(_guardrails([r for _, r in ranked[:TOP]], store))
    return out


def group_of(ex: Example) -> str:
    """Bootstrap group: YTM source playlist, else MPD pid, else the example itself."""
    src = ex.meta.get("source_example_id")
    if src is not None:
        return f"src:{src}"
    if ex.meta.get("pid") is not None:
        return f"pid:{ex.meta['pid']}"
    return f"ex:{ex.example_id}"


def _metric_names(per_example: dict) -> list[str]:
    """Every per-example field except META_FIELDS."""
    first = next(iter(per_example.values()))
    return sorted(k for k in first if k not in META_FIELDS)


def _boot_ci(values: np.ndarray, groups: list, n_boot: int, seed: int):
    """95% percentile CI of the example-weighted mean, resampling whole groups with replacement.

    NaN entries (undefined guardrails) are left out of that metric's means; draws in which a
    metric has no defined value are ignored by the percentile."""
    labels = sorted(set(map(str, groups)))
    index = {g: i for i, g in enumerate(labels)}
    gi = np.array([index[str(g)] for g in groups])
    valid = ~np.isnan(values)
    sums = np.zeros((len(labels), values.shape[1]))
    counts = np.zeros((len(labels), values.shape[1]))
    np.add.at(sums, gi, np.where(valid, values, 0.0))
    np.add.at(counts, gi, valid.astype("float64"))
    draw = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.full(values.shape[1], np.nan), np.full(values.shape[1], np.nan)
    ok = ~np.all(np.isnan(means), axis=0)
    if ok.any():
        lo[ok], hi[ok] = np.nanpercentile(means[:, ok], [2.5, 97.5], axis=0)
    return lo, hi


def _num(x):
    return None if x is None or np.isnan(x) else float(x)


def _summary(per_example: dict, ids: list[str], names, n_boot, seed, group_key) -> dict:
    """Per-metric {mean, lo, hi} plus guardrail_n (examples with a non-empty top 5)."""
    values = np.array([[np.nan if per_example[i][m] is None else per_example[i][m] for m in names]
                       for i in ids], dtype="float64")
    groups = [per_example[i][group_key] if group_key else i for i in ids]
    lo, hi = _boot_ci(values, groups, n_boot, seed)
    valid = ~np.isnan(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(valid, values, 0.0).sum(axis=0) / valid.sum(axis=0)
    out = {m: {"mean": _num(mean[j]), "lo": _num(lo[j]), "hi": _num(hi[j])} for j, m in enumerate(names)}
    out["guardrail_n"] = sum(1 for i in ids if any(per_example[i].get(g) is not None for g in GUARDRAILS))
    return out


def aggregate(per_example: dict[str, dict], *, n_boot=1000, seed=0, group_key=None) -> dict:
    """{"overall": {metric: {mean, lo, hi}, "guardrail_n": int}, "n_seeds=<n>": {...}}.

    Means are example-weighted with group-bootstrap 95% CIs; guardrail means cover only the
    `guardrail_n` examples whose top 5 is non-empty (None values are skipped).

    `group_key` names a per-example field (e.g. "group" from `group_of`); None resamples examples.
    Each slice uses a fresh generator seeded with `seed`, so results do not depend on slice order."""
    ids = sorted(per_example)
    names = _metric_names(per_example)
    out = {"overall": _summary(per_example, ids, names, n_boot, seed, group_key)}
    sizes = sorted({per_example[i].get("n_seeds") for i in ids if per_example[i].get("n_seeds") is not None})
    for n in sizes:
        sub = [i for i in ids if per_example[i].get("n_seeds") == n]
        out[f"n_seeds={n}"] = _summary(per_example, sub, names, n_boot, seed, group_key)
    return out


def paired_delta(a_per_ex, b_per_ex, metric, *, n_boot=1000, seed=0, group_key=None, n_seeds=None) -> dict:
    """mean(a - b) on `metric` over the same examples, with a paired group-bootstrap 95% CI.

    Both runs must have the same example IDs, and (with `group_key`) the same group and n_seeds per
    example. `n_seeds` restricts to that seed-count slice. Examples where either side is None
    (empty top 5, guardrails only) are skipped."""
    if set(a_per_ex) != set(b_per_ex):
        raise ValueError("paired_delta needs the same example IDs in both runs")
    for field in ((group_key,) if group_key else ()) + ("n_seeds",):
        bad = [i for i in a_per_ex if a_per_ex[i].get(field) != b_per_ex[i].get(field)]
        if bad:
            raise ValueError(f"paired_delta: {field} differs between runs for {len(bad)} examples, e.g. {bad[:3]}")
    ids = [i for i in sorted(a_per_ex) if (n_seeds is None or a_per_ex[i].get("n_seeds") == n_seeds)
           and a_per_ex[i][metric] is not None and b_per_ex[i][metric] is not None]
    if not ids:
        return {"delta": None, "lo": None, "hi": None}
    diff = np.array([[a_per_ex[i][metric] - b_per_ex[i][metric]] for i in ids], dtype="float64")
    groups = [a_per_ex[i][group_key] if group_key else i for i in ids]
    lo, hi = _boot_ci(diff, groups, n_boot, seed)
    return {"delta": float(diff.mean()), "lo": float(lo[0]), "hi": float(hi[0])}
