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
    return load_eras(include_eval=include_eval)


def era_maps(include_eval: bool) -> dict[str, dict[str, str]]:
    """{source: {key: era label}} for both era sources; missing labels are absent."""
    df = eras(include_eval)
    return {s: {k: v for k, v in df[col].items() if v is not None} for s, col in SOURCES.items()}


def era_label(m: dict, key: str) -> str:
    return m.get(key) or "unknown"


def boot_stat(values, groups, fn=np.mean, *, n_boot=N_BOOT, seed=SEED) -> dict:
    """{n, n_groups, mean(fn), lo, hi}: 95% percentile CI resampling whole groups. Means use the
    scorer's `_boot_ci`; other statistics (e.g. median) resample groups the same way."""
    v = np.asarray(values, dtype="float64")
    groups = [str(g) for g in groups]
    out = {"n": int(len(v)), "n_groups": len(set(groups))}
    if not len(v):
        return {**out, "mean": None, "lo": None, "hi": None}
    if fn is np.mean:
        lo, hi = _boot_ci(v.reshape(-1, 1), groups, n_boot, seed)
        lo, hi = float(lo[0]), float(hi[0])
    else:
        labels = sorted(set(groups))
        idx = {g: np.flatnonzero(np.asarray(groups) == g) for g in labels}
        draw = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
        stats = [fn(v[np.concatenate([idx[labels[j]] for j in d])]) for d in draw]
        lo, hi = (float(x) for x in np.percentile(stats, [2.5, 97.5]))
    return {**out, "mean": float(fn(v)), "lo": lo, "hi": hi}


def by_era(records, field, source, *, fn=np.mean, eras_=ERA_ORDER, group="group") -> dict:
    """{era: boot_stat} of `field` over records whose era (by `source`) is each label; empty eras skipped."""
    out = {}
    for e in eras_:
        sub = [r for r in records if r[SOURCES[source]] == e and r[field] is not None]
        if sub:
            out[e] = boot_stat([r[field] for r in sub], [r[group] for r in sub], fn)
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
    """'mean [lo, hi]' for a boot_stat dict."""
    if not s or s.get("mean") is None:
        return "-"
    f = lambda x: "na" if x is None else f"{x:.{digits}f}"
    return f"{f(s['mean'])} [{f(s['lo'])}, {f(s['hi'])}]"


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
        if kind == "full+pool":
            touch_ytm("temporal study: full+pool catalog keys")
        return self._get(f"store:{kind}", lambda: load_catalog(kind))

    @property
    def maps(self) -> dict:
        """Era maps incl. eval songs (catalog keys keep their catalog labels)."""
        return self._get("maps", lambda: era_maps(True))

    def encoder(self):
        from evaluation.run_context import _default_encoder
        return self._get("encoder", _default_encoder)
