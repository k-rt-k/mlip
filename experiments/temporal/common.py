"""Shared plumbing for the temporal-shift analyses: test-touch guard, era lookups, group-bootstrap
rates, query building on masked inputs, and deterministic JSON/markdown/figure output."""
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from autoresearch import leaderboard
from autoresearch.paths import data_path
from evaluation.examples import for_mode, load_examples, mask_inputs
from evaluation.run import split_path
from evaluation.scoring import _boot_ci, group_of
from spotify.src.eras import ERAS

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "temporal"
FIGS = OUT / "figures"
N_BOOT = 1000
SEED = 0
ERA_ORDER = [label for label, _, _ in ERAS] + ["unknown"]
IN_WINDOW = ("<=2009", "2010-13", "2014-17")      # eras inside the MPD catalog window (<= Nov 2017)
POST_2017 = ("2018-20", "2021+")
SOURCES = {"isrc": "era_isrc", "deezer": "era_deezer"}   # both era sources are always reported
METHODS = {"seed_centroid": "seeds", "clap_text": "prompt"}  # method -> input mode
# improved CLAP (clap_plus: popularity rerank, text adapter), scored by the harness (top-50 membership only)
PLUS = {"clap_plus_seeds": "seeds", "clap_plus_text": "prompt"}
RUN_METHODS = {**METHODS, **PLUS}   # methods with saved ytm-test harness runs (intervention, distractors)


def temporal_dir(*parts) -> Path:
    """Large intermediates (never in Git)."""
    p = data_path("temporal", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


_TOUCHED: list = []


def touch_ytm(purpose: str) -> None:
    """Log one ytm-test touch per process before any held-out song is read."""
    if _TOUCHED:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    leaderboard.log_test_touch({"run_id": f"temporal-{stamp}-{os.getpid()}", "name": "experiments.temporal",
                                "split": "ytm-test", "purpose": purpose})
    _TOUCHED.append(stamp)


def load_split(name: str, mode: str | None = None):
    """Examples of mpd-dev or ytm-test (touch logged first); mpd-test is refused."""
    if name == "mpd-test":
        raise PermissionError("mpd-test is never used by the temporal study")
    if name == "ytm-test":
        touch_ytm("temporal study: catalog gap / encoder gap / intervention")
    ex = load_examples(split_path(name))
    return for_mode(ex, mode) if mode else ex


@lru_cache(maxsize=2)
def eras(include_eval: bool):
    """Era table indexed by recording key (`evaluation.era_lookup.load_eras`)."""
    from evaluation.era_lookup import load_eras
    if include_eval:
        touch_ytm("temporal study: eval-song era labels")
    return load_eras(include_eval=include_eval, touch_logged=include_eval)   # touch_ytm above counts once


def era_maps(include_eval: bool) -> dict[str, dict[str, str]]:
    """{source: {key: era label}} for both era sources; missing labels are absent."""
    df = eras(include_eval)
    return {s: {k: v for k, v in df[col].items() if v is not None} for s, col in SOURCES.items()}


def era_label(m: dict, key: str) -> str:
    return m.get(key) or "unknown"


SMALL_N = 30      # binary cells below this n (or with 0 / n hits) get an exact interval instead of the bootstrap
TINY_N = 10       # cells below this n are flagged and kept out of summary sentences


def exact_ci(k: float, n: float, alpha=0.05) -> tuple[float, float]:
    """Clopper-Pearson interval for k successes of n (real-valued k, n allowed: effective counts)."""
    from scipy.stats import beta
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k <= 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def _group_draws(groups, n_boot, seed):
    labels = sorted(set(groups))
    idx = {g: np.flatnonzero(np.asarray(groups) == g) for g in labels}
    draw = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
    return [np.concatenate([idx[labels[j]] for j in d]) for d in draw]


def boot_stat(values, groups, fn=np.mean, *, binary=False, n_boot=N_BOOT, seed=SEED) -> dict:
    """{n, n_groups, mean(fn), lo, hi, ci}: 95% percentile CI resampling whole groups (`ci`="bootstrap").
    Means use the scorer's `_boot_ci`. With `binary`, also `hits`; cells with 0 or n hits or n < SMALL_N
    use a Clopper-Pearson interval on the effective sample (n_eff = number of groups, hits scaled to it:
    conservative for clustered songs; `ci`="exact"). `tiny` marks n < TINY_N."""
    v = np.asarray(values, dtype="float64")
    groups = [str(g) for g in groups]
    out = {"n": int(len(v)), "n_groups": len(set(groups)), "tiny": len(v) < TINY_N}
    if not len(v):
        return {**out, "mean": None, "lo": None, "hi": None, "ci": None}
    if binary:
        out["hits"] = int(v.sum())
        if out["hits"] in (0, len(v)) or len(v) < SMALL_N:
            n_eff = min(len(v), out["n_groups"])
            lo, hi = exact_ci(out["hits"] * n_eff / len(v), n_eff)
            return {**out, "mean": float(v.mean()), "lo": lo, "hi": hi, "ci": "exact"}
    if fn is np.mean:
        lo, hi = _boot_ci(v.reshape(-1, 1), groups, n_boot, seed)
        lo, hi = float(lo[0]), float(hi[0])
    else:
        stats = [fn(v[rows]) for rows in _group_draws(groups, n_boot, seed)]
        lo, hi = (float(x) for x in np.percentile(stats, [2.5, 97.5]))
    return {**out, "mean": float(fn(v)), "lo": lo, "hi": hi, "ci": "bootstrap"}


def boot_diff(values, groups, in_a, in_b, *, n_boot=N_BOOT, seed=SEED) -> dict:
    """mean(values[in_a]) - mean(values[in_b]) with a 95% CI resampling the union of groups jointly
    (keeps within-group pairing when a group contributes to both sides)."""
    v = np.asarray(values, "float64")
    a, b = np.asarray(in_a, bool), np.asarray(in_b, bool)
    if not a.any() or not b.any():
        return {"diff": None, "lo": None, "hi": None, "n_a": int(a.sum()), "n_b": int(b.sum())}
    diffs = []
    for rows in _group_draws([str(g) for g in groups], n_boot, seed):
        ra, rb = rows[a[rows]], rows[b[rows]]
        if len(ra) and len(rb):
            diffs.append(v[ra].mean() - v[rb].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(v[a].mean() - v[b].mean()), "lo": float(lo), "hi": float(hi),
            "n_a": int(a.sum()), "n_b": int(b.sum())}


def boot_slope(x, y, groups, *, n_boot=N_BOOT, seed=SEED) -> dict:
    """OLS slope of y on x with a 95% group-bootstrap CI."""
    x, y = np.asarray(x, "float64"), np.asarray(y, "float64")
    slope = lambda r: float(np.polyfit(x[r], y[r], 1)[0]) if np.ptp(x[r]) > 0 else np.nan
    draws = [slope(r) for r in _group_draws([str(g) for g in groups], n_boot, seed)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"slope": slope(np.arange(len(x))), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


def by_era(records, field, source, *, fn=np.mean, binary=False, eras_=ERA_ORDER, group="group") -> dict:
    """{era: boot_stat} of `field` over records whose era (by `source`) is each label; empty eras skipped."""
    out = {}
    for e in eras_:
        sub = [r for r in records if r[SOURCES[source]] == e and r[field] is not None]
        if sub:
            out[e] = boot_stat([r[field] for r in sub], [r[group] for r in sub], fn, binary=binary)
    return out


def hidden_records(examples, maps, store_keys=None) -> list[dict]:
    """One record per (example, hidden key, not a seed key): group, both era labels, in-catalog flag."""
    present = set(store_keys) if store_keys is not None else None
    out = []
    for e in examples:
        for k in sorted(set(e.hidden_keys) - set(e.seed_keys)):
            r = {"example_id": e.example_id, "group": group_of(e), "key": k,
                 **{SOURCES[s]: era_label(maps[s], k) for s in SOURCES}}
            if present is not None:
                r["in_catalog"] = k in present
            out.append(r)
    return out


def build_queries(examples, mode, store, *, encode=None):
    """Query vectors from mode-masked inputs via the baseline helpers. Returns (examples kept, (N, D))."""
    from evaluation.run_context import RunContext
    from experiments.autoresearch.methods.baselines import _text_queries, centroid
    masked = [mask_inputs(e, mode) for e in examples]
    allowed = frozenset(v for m in masked for v in m.meta.get("seed_video_ids") or ())
    ctx = RunContext(store, allowed_video_ids=allowed, encode_text=encode)
    if mode == "prompt":
        q = _text_queries(masked, ctx)
    else:
        q = {m.example_id: centroid(ctx.seed_vectors(m)) for m in masked}
    keep = [(e, q[m.example_id]) for e, m in zip(examples, masked) if q.get(m.example_id) is not None]
    dim = store.vectors.shape[1]
    return [e for e, _ in keep], np.asarray([v for _, v in keep], dtype="float32").reshape(len(keep), dim)


def _clean(x):
    if isinstance(x, float):
        return None if np.isnan(x) else round(x, 6)
    if isinstance(x, (np.floating,)):
        return _clean(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def write_json(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(_clean(payload), indent=1, sort_keys=True) + "\n")
    return p


def write_md(name: str, text: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.md"
    p.write_text(text.rstrip() + "\n")
    return p


def fmt(s: dict | None, digits=3) -> str:
    """'mean [lo, hi]' for a boot_stat dict, plus 'hits/n' for binary cells, '*' for exact CIs and
    '(n<10)' for tiny cells; a `diff` dict prints 'diff [lo, hi]'."""
    if not s or s.get("mean", s.get("diff")) is None:
        return "-"
    f = lambda x: "na" if x is None else f"{x:.{digits}f}"
    out = f"{f(s.get('mean', s.get('diff')))} [{f(s['lo'])}, {f(s['hi'])}]"
    if "hits" in s:
        out += f" ({s['hits']}/{s['n']}{'*' if s.get('ci') == 'exact' else ''})"
    if s.get("tiny"):
        out += " (n<10)"
    return out


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def era_table(tables: dict[str, dict], label="rate", digits=3) -> str:
    """Markdown: one row per era, one column pair (value, n) per named per-era table."""
    eras_ = [e for e in ERA_ORDER if any(e in t for t in tables.values())]
    headers = ["era"] + [h for name in tables for h in (f"{name} {label}", "n")]
    rows = [[e] + [c for t in tables.values() for c in (fmt(t.get(e), digits), (t.get(e) or {}).get("n", 0))]
            for e in eras_]
    return md_table(headers, rows)


def bar_figure(name: str, series: dict[str, dict], title: str, ylabel: str, cats=None) -> Path:
    """Grouped bars with 95% CI whiskers; `series` maps legend label -> {category: boot_stat}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = cats or [e for e in ERA_ORDER if any(e in s for s in series.values())]
    width = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(cats) + 2), 3.6))
    for i, (lab, s) in enumerate(series.items()):
        xs = np.arange(len(cats)) + (i - (len(series) - 1) / 2) * width
        m = [(s.get(c) or {}).get("mean") for c in cats]
        y = np.array([np.nan if v is None else v for v in m])
        lo = np.array([np.nan if (s.get(c) or {}).get("lo") is None else s[c]["lo"] for c in cats])
        hi = np.array([np.nan if (s.get(c) or {}).get("hi") is None else s[c]["hi"] for c in cats])
        ax.bar(xs, np.nan_to_num(y), width, label=lab)
        ax.errorbar(xs, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none", ecolor="k",
                    capsize=2, lw=0.8)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if len(series) > 1:
        ax.legend(fontsize=7)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{name}.png"
    fig.savefig(p, dpi=110, metadata={"Software": None})
    plt.close(fig)
    return p


SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")   # categorical slots 1-4 (dataviz reference palette)
MUTED = "#a3a29b"
INK, INK2 = "#0b0b0b", "#52514e"


def _save(fig, name: str) -> Path:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{name}.png"
    fig.savefig(p, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return p


def heatmap_figure(name: str, values, rows, cols, title: str, label: str, *, digits=2, vmin=None, vmax=None) -> Path:
    """Annotated single-hue heatmap (light = low, dark = high); NaN cells blank."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    v = np.asarray(values, dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f0f6fe", "#86b6ef", "#2a78d6", "#104281"]).with_extremes(
        bad="#ffffff")
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.4, 0.32 * len(rows) + 1.3))
    im = ax.imshow(np.ma.masked_invalid(v), cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    hi = np.nanmax(v) if vmax is None else vmax
    lo = np.nanmin(v) if vmin is None else vmin
    for (i, j), x in np.ndenumerate(v):
        if np.isfinite(x):
            dark = (x - lo) / max(hi - lo, 1e-12) > 0.55
            ax.text(j, i, f"{x:.{digits}f}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label, fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9, color=INK)
    return _save(fig, name)


def dot_figure(name: str, stats: dict[str, dict], title: str, xlabel: str, *, zero=0.0, groups=None) -> Path:
    """Horizontal dot + 95% CI per row, sorted by mean. Rows whose CI excludes `zero` are coloured by side
    (below: slot 2, above: slot 1), others muted; `groups` {row: tag} appends a tag to the label."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(stats.items(), key=lambda kv: kv[1]["mean"])
    fig, ax = plt.subplots(figsize=(5.6, 0.24 * len(items) + 1.2))
    for i, (k, s) in enumerate(items):
        c = SERIES[1] if s["hi"] < zero else SERIES[0] if s["lo"] > zero else MUTED
        ax.plot([s["lo"], s["hi"]], [i, i], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(s["mean"], i, "o", ms=5, color=c, mec="white", mew=1)
    ax.axvline(zero, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(range(len(items)), [f"{k} ({groups[k]})" if groups and groups.get(k) else k for k, _ in items],
                  fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, length=0)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=9, color=INK)
    return _save(fig, name)


def grouped_bars(name: str, series: dict[str, dict], cats, title: str, ylabel: str, *, ylim=None, counts=False) -> Path:
    """Thin grouped bars (palette slots in fixed order) with CI whiskers when stats carry lo/hi; legend for >= 2
    series. `series` maps label -> {category: {"mean", "lo"?, "hi"?}}; `counts` labels bars with their value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    width = 0.78 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.95 * len(cats) + 1.6), 3.2))
    base = ylim[0] if ylim else 0
    for i, (lab, st) in enumerate(series.items()):
        xs = np.arange(len(cats)) + (i - (len(series) - 1) / 2) * width
        y = np.array([np.nan if st.get(c) is None else st[c]["mean"] for c in cats], dtype=float)
        ax.bar(xs, np.nan_to_num(y - base), width * 0.92, bottom=base, color=SERIES[i], label=lab)
        lo = np.array([np.nan if (st.get(c) or {}).get("lo") is None else st[c]["lo"] for c in cats], dtype=float)
        hi = np.array([np.nan if (st.get(c) or {}).get("hi") is None else st[c]["hi"] for c in cats], dtype=float)
        if np.isfinite(lo).any():
            ax.errorbar(xs, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none", ecolor=INK2,
                        capsize=2, lw=0.8)
        if counts:
            for x, v in zip(xs, y):
                if np.isfinite(v) and v > 0:
                    ax.text(x, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(np.arange(len(cats)), cats, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(labelsize=7, length=0)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if len(series) > 1:
        ax.legend(fontsize=7, frameon=False)
    ax.set_title(title, fontsize=9, color=INK)
    return _save(fig, name)


class Shared:
    """Lazily loaded resources reused across analyses in one run_all invocation."""

    def __init__(self):
        self._c = {}

    def _get(self, name, make):
        if name not in self._c:
            self._c[name] = make()
        return self._c[name]

    def store(self, kind: str):
        from evaluation.catalog_store import load_catalog
        if kind.startswith("full+pool"):
            touch_ytm(f"temporal study: {kind} catalog keys")
        return self._get(f"store:{kind}", lambda: load_catalog(kind))

    @property
    def maps(self) -> dict:
        """Era maps incl. eval songs (catalog keys keep their catalog labels)."""
        return self._get("maps", lambda: era_maps(True))

    def harness(self, name, spec, mode, extra) -> tuple[dict, dict]:
        """(per_example, predictions) of `spec` on mpd-dev / full via `evaluation.run.evaluate` (masked inputs,
        opaque ids, n_seeds slices; no leaderboard row). Cached on disk by split, config, catalog and method file."""
        return self._get(f"harness:{name}", lambda: _harness(self, name, spec, mode, extra))

    def encoder(self):
        from evaluation.run_context import _default_encoder
        return self._get("encoder", _default_encoder)


def _harness(sh, name, spec, mode, extra):
    import hashlib
    import importlib
    from autoresearch.gpu_lock import gpu_slot
    from autoresearch.provenance import file_hash
    from evaluation.run import evaluate, opaque_key, resolve_method
    store, path = sh.store("full"), split_path("mpd-dev")
    cfg = {"name": f"temporal-{name}", "mode": mode, "catalog": "full", "seed": 0, "k_out": 50, **extra}
    mod_file = importlib.import_module(spec.partition(":")[0]).__file__
    stamp = hashlib.sha256(json.dumps([file_hash(path), spec, cfg, file_hash(mod_file), len(store.ids),
                                       hashlib.sha256("\n".join(store.ids).encode()).hexdigest()],
                                      sort_keys=True).encode()).hexdigest()[:12]
    cache = temporal_dir("harness", f"{name}-{stamp}.json")
    if cache.exists():
        d = json.loads(cache.read_text())
        return d["per_example"], d["predictions"]
    examples = load_split("mpd-dev", mode)
    with gpu_slot("infer", label=cfg["name"]):
        per_ex, preds = evaluate(resolve_method(spec), examples, store, cfg, [0], key=opaque_key(path))
    from evaluation.catalog_store import _atomic_write_text
    _atomic_write_text(cache, json.dumps({"per_example": per_ex, "predictions": preds}, sort_keys=True))
    return per_ex, preds


CONFIGS = REPO / "experiments" / "autoresearch" / "configs"
KNN_CONFIG = CONFIGS / "cooc-knn-seeds-a0.3-g0.5.yaml"
HARNESS_CONFIGS = {"item_knn": KNN_CONFIG,                       # committed configs of harness-scored methods
                   "clap_plus_seeds": CONFIGS / "clap_plus-seeds.yaml",
                   "clap_plus_text": CONFIGS / "clap_plus-prompt.yaml"}
_RUN_KEYS = {"name", "method", "split", "mode", "catalog", "seed", "k_out"}


def harness_spec(name: str) -> tuple[str, str, dict]:
    """(method spec, mode, extra cfg) of the committed config of harness-scored method `name`."""
    from autoresearch.provenance import load_config
    cfg = load_config(HARNESS_CONFIGS[name])
    return cfg["method"], cfg["mode"], {k: v for k, v in cfg.items() if k not in _RUN_KEYS}


def knn_spec() -> tuple[str, str, dict]:
    """(method spec, mode, extra cfg) of the committed item_knn config (alpha .3, gamma .5)."""
    return harness_spec("item_knn")


def run_log(name: str) -> dict:
    """{config name: run id} saved by earlier ytm-test harness runs ({} if none)."""
    p = temporal_dir(name)
    return json.loads(p.read_text()) if p.exists() else {}


def ensure_runs(log_name: str, configs: dict, *, reuse: bool, allow_dirty=False) -> dict:
    """{key: run dir} for {key: config path}. reuse: saved runs only, and score (logged ytm-test touch) just the
    configs missing from the log; otherwise score every config again. The log keeps earlier entries."""
    from autoresearch.gpu_lock import gpu_slot
    from autoresearch.paths import data_path
    from autoresearch.provenance import load_config
    from evaluation.run import run_config
    log, out = run_log(log_name), {}
    for key, path in configs.items():
        cfg = load_config(path)
        if not (reuse and cfg["name"] in log):
            with gpu_slot("infer", label=cfg["name"]):
                log[cfg["name"]] = run_config(cfg, allow_dirty=allow_dirty, test=True, repo=REPO).run_id
            temporal_dir(log_name).write_text(json.dumps(log, indent=1, sort_keys=True))
        out[key] = data_path("autoresearch", "runs") / log[cfg["name"]]
    return out
