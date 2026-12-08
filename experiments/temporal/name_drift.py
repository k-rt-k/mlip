"""Q6 concept drift in playlist names: does what users put under a mood word ("chill", "sad", "workout") change
between 2013 and 2017, and does CLAP's reading of the word keep up?

MPD training playlists (mpd-dev/test excluded) whose normalised title contains a frozen mood/activity term as a whole
token (`mood_terms.yaml`; no popularity terms, no genres), binned by modified_at year (<=2013, 2014..2017; last
edit, not creation). A playlist is its mean CLAP audio vector (track-count weighted). Background = up to BG random
playlists per year; every measure subtracts the same-year background, so the catalog-wide shift in song era mix
(newer releases every year) is not counted as drift of a term.
  usage share        n(term, year) / n(year): word-usage drift.
  audio drift        r(term, year) = mean term playlist - mean background playlist (the term's direction in audio
                     space). drift = cos(r_2017a, r_2017b) - cos(r_year, r_2017a), playlists resampled B times with
                     n = n(term, year) on both sides, so the 2017-vs-2017 term is the no-drift value at that sample
                     size. 0 = no drift; CI = percentile over draws.
  CLAP alignment     per playlist cos(CLAP text(term), playlist vector) minus the year's background mean: how well
                     the word's CLAP text embedding points at what users filed under it. Slope per year with a
                     playlist-bootstrap CI; a negative slope means CLAP's concept and users' concept diverge over time.
Only 2013-2017 playlists exist in MPD; post-2017 naming needs newer playlists (not available here).
"""
from datetime import datetime, timezone

import numpy as np
import yaml

from autoresearch.gpu_lock import gpu_slot
from evaluation.train_matrix import load_train_matrix
from experiments.autoresearch.methods.title import normalize
from experiments.temporal.common import (REPO, boot_slope, boot_stat, dot_figure, exact_ci, fmt, heatmap_figure,
                                         md_table, write_json, write_md)

TERMS = REPO / "experiments" / "temporal" / "mood_terms.yaml"
YEARS = (2013, 2014, 2015, 2016, 2017)    # 2013 = <=2013
LAST = 2017
MIN_N = 50
BG = 20_000
B = 200
SEED = 0


def load_terms(path=TERMS) -> dict[str, str]:
    """{term: kind} in file order."""
    return {t: kind for kind, terms in yaml.safe_load(path.read_text()).items() for t in terms}


def year_bins(modified_at) -> np.ndarray:
    return np.array([max(YEARS[0], datetime.fromtimestamp(int(t), timezone.utc).year) for t in modified_at])


def playlist_vectors(X, rows, vectors) -> np.ndarray:
    """Unit mean audio vector per playlist row (track counts as weights)."""
    sub = X[rows]
    m = np.asarray(sub @ vectors) / np.maximum(np.asarray(sub.sum(1)), 1)
    return (m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def audio_drift(term_vecs, bg_mean, n, rng) -> dict:
    """{year: drift stat} vs LAST; term_vecs/bg_mean are {year: array}; sample size n[year] on both sides."""
    out = {}
    last = term_vecs[LAST]
    for y in YEARS:
        if y == LAST or n.get(y, 0) < MIN_N:
            continue
        draws = []
        for _ in range(B):
            pick = lambda v: v[rng.integers(0, len(v), n[y])].mean(0)
            ry = _unit(pick(term_vecs[y]) - bg_mean[y])
            ra, rb = _unit(pick(last) - bg_mean[LAST]), _unit(pick(last) - bg_mean[LAST])
            draws.append(float(ra @ rb - ry @ ra))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[y] = {"mean": float(np.mean(draws)), "lo": float(lo), "hi": float(hi), "n": int(n[y]), "ci": "bootstrap"}
    return out


def run(sh) -> dict:
    store = sh.store("full")
    tm = load_train_matrix(store.ids)
    years = year_bins(tm.modified_at)
    toks = [set(normalize(t).split()) for t in tm.titles]
    terms = load_terms()
    rng = np.random.default_rng(SEED)
    n_year = {y: int((years == y).sum()) for y in YEARS}
    bg_rows = {y: np.sort(rng.choice(np.flatnonzero(years == y), min(BG, n_year[y]), replace=False)) for y in YEARS}
    bg_vecs = {y: playlist_vectors(tm.X, bg_rows[y], store.vectors) for y in YEARS}
    bg_mean = {y: bg_vecs[y].mean(0) for y in YEARS}
    with gpu_slot("infer", label="temporal-name_drift"):
        text = np.asarray(sh.encoder()(list(terms)), dtype=np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    res = {"n_playlists_by_year": n_year, "terms": {}}
    for i, (term, kind) in enumerate(terms.items()):
        rows = np.array([r for r, tk in enumerate(toks) if term in tk])
        vecs = playlist_vectors(tm.X, rows, store.vectors)
        yr = years[rows]
        by_year = {y: vecs[yr == y] for y in YEARS}
        n = {y: int(len(v)) for y, v in by_year.items()}
        bg_align = {y: float((bg_vecs[y] @ text[i]).mean()) for y in YEARS}
        align = vecs @ text[i] - np.array([bg_align[y] for y in yr])
        ok = np.array([n[y] >= MIN_N for y in yr])
        res["terms"][term] = {
            "kind": kind, "n": n,
            "usage_per_1k": {y: {"mean": 1000 * n[y] / n_year[y],
                                 **dict(zip(("lo", "hi"), (1000 * v for v in exact_ci(n[y], n_year[y]))))}
                             for y in YEARS},
            "audio_drift_vs_2017": audio_drift(by_year, bg_mean, n, rng) if n[LAST] >= MIN_N else {},
            "clap_alignment": {y: boot_stat(align[yr == y], tm.pids[rows][yr == y]) for y in YEARS if n[y] >= MIN_N},
            "clap_alignment_slope": boot_slope(yr[ok], align[ok], tm.pids[rows][ok])}
    res["answer"] = _answer(res)
    res["figures"] = _figures(res)
    write_json("name_drift", res)
    write_md("name_drift", _markdown(res))
    return res


def _answer(res) -> str:
    T = res["terms"]
    first = lambda t: next(iter(T[t]["audio_drift_vs_2017"].values()), None)
    drifted = [t for t in T if first(t) and first(t)["lo"] > 0]
    tested = [t for t in T if first(t)]
    down = [t for t in T if T[t]["clap_alignment_slope"]["hi"] < 0]
    up = [t for t in T if T[t]["clap_alignment_slope"]["lo"] > 0]
    rise = sorted(T, key=lambda t: -T[t]["usage_per_1k"][LAST]["mean"] / max(T[t]["usage_per_1k"][2014]["mean"], 1e-9))[:3]
    return (f"Audio drift (earliest year with >= {MIN_N} playlists vs 2017, beyond the same-size 2017-vs-2017 value, "
            f"background-adjusted): {len(drifted)}/{len(tested)} terms ({', '.join(drifted) or 'none'}). CLAP text-audio "
            f"alignment falls over 2013-2017 for {len(down)} ({', '.join(down) or 'none'}) and rises for {len(up)} "
            f"({', '.join(up) or 'none'}). Largest usage growth 2014->2017: "
            + ", ".join(f"{t} x{T[t]['usage_per_1k'][LAST]['mean'] / T[t]['usage_per_1k'][2014]['mean']:.1f}" for t in rise) + ".")


def _figures(res) -> dict:
    T = res["terms"]
    years = YEARS[:-1]
    grid = [[(T[t]["audio_drift_vs_2017"].get(y) or {}).get("mean", np.nan) for y in years] for t in T]
    heatmap_figure("name_drift_audio", grid, [f"{t} ({T[t]['kind'].split('_')[0]})" for t in T],
                   ["<=2013" if y == YEARS[0] else str(y) for y in years],
                   "What users file under each term, vs 2017 (background-adjusted)", "audio drift (0 = none)",
                   digits=2, vmin=0)
    slope = {t: {"mean": T[t]["clap_alignment_slope"]["slope"], "lo": T[t]["clap_alignment_slope"]["lo"],
                 "hi": T[t]["clap_alignment_slope"]["hi"]} for t in T}
    dot_figure("name_drift_alignment", slope, "CLAP text-audio alignment of each term, change per year 2013-2017",
               "slope of alignment (cosine per year); orange = falling, blue = rising, grey = CI includes 0")
    return {"name_drift_audio": "Background-adjusted audio drift of each mood/activity term's MPD playlists, year vs "
                                "2017, minus the same-size 2017-vs-2017 value (0 = no drift); blank = fewer than "
                                f"{MIN_N} playlists. CIs in name_drift.md.",
            "name_drift_alignment": "Per-year slope of CLAP text-audio alignment (term text vs playlist audio, minus "
                                    "the year's background), 2013-2017, with 95% playlist-bootstrap CIs."}


def _markdown(res) -> str:
    T = res["terms"]
    f3 = lambda s: "-" if not s else f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"
    md = ["# Concept drift in mood playlist names (MPD training playlists, 2013-2017)", "",
          "Terms frozen in `experiments/temporal/mood_terms.yaml` before scoring. Year = modified_at (last edit); "
          "2013 = <=2013. Playlists per year: " + ", ".join(f"{y}: {n:,}" for y, n in res["n_playlists_by_year"].items())
          + ". Audio drift: background-adjusted term direction, year vs 2017, minus the same-size 2017-vs-2017 "
          "value (0 = no drift). Alignment: cos(CLAP text of the term, playlist audio) minus the year's background.", "",
          "## Usage per 1k playlists", "",
          md_table(["term", "kind", *map(str, YEARS)],
                   [[t, T[t]["kind"], *(f"{T[t]['usage_per_1k'][y]['mean']:.2f}" for y in YEARS)] for t in T]), "",
          "## Audio drift vs 2017", "",
          md_table(["term", *(str(y) for y in YEARS[:-1])],
                   [[t, *(f3(T[t]["audio_drift_vs_2017"].get(y)) for y in YEARS[:-1])] for t in T]), "",
          "## CLAP text-audio alignment", "",
          md_table(["term", *map(str, YEARS), "slope / year"],
                   [[t, *(fmt(T[t]["clap_alignment"].get(y)) if y in T[t]["clap_alignment"] else "-" for y in YEARS),
                     f"{T[t]['clap_alignment_slope']['slope']:+.4f} [{T[t]['clap_alignment_slope']['lo']:+.4f}, "
                     f"{T[t]['clap_alignment_slope']['hi']:+.4f}]"] for t in T])]
    return "\n".join(md)
