"""Q5 embedding drift: do CLAP audio embeddings of newer songs sit elsewhere in the space than the catalog's?

Catalog rows only (no ytm-test touch). Groups by ISRC era:
  MPD <era>    full catalog rows (Spotify playlists to Nov 2017; selection = playlisted by 2017 users),
  DISCO <era>  LAION-DISCO-12M songs not in MPD, embedded by the same Deezer-preview + pinned-CLAP pipeline:
               2018+ from the post-2017 extension (post2017/clap.npz), pre-2018 from a control sample of the
               candidates the extension dropped as out_of_era (post2017/control/clap.npz). DISCO-vs-DISCO
               contrasts hold selection fixed, so they separate release era from "MPD vs DISCO" selection.
Per group (<= N songs, seeded sample):
  centroid cosine to the reference group,
  probe AUC: 5-fold logistic regression separating the group from the reference (0.5 = indistinguishable),
  NN cosine: cosine to the nearest full-catalog row, ignoring near-duplicates (cos > DUP; same recording),
    i.e. how well the 2017 catalog's neighbourhood covers the group; artist-group bootstrap CIs,
  spread: mean pairwise cosine within the group (higher = more concentrated).
"""
import numpy as np

from autoresearch.paths import data_path
from evaluation.era_lookup import load_eras
from spotify.src.eras import era_of, isrc_year
from experiments.temporal.common import (IN_WINDOW, POST_2017, boot_stat, fmt, grouped_bars, heatmap_figure, md_table,
                                         write_json, write_md)

N = 5000
DUP = 0.99
K = 20
SEED = 0
REF = "MPD 2014-17"
DISCO_REF = "DISCO 2014-17"


def _sample(rows, n=N, seed=SEED):
    rows = np.asarray(rows)
    return rows if len(rows) <= n else np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))


def _disco(path, eras_wanted):
    """{group: (vectors, artists)} from a post2017_collect clap.npz, by ISRC era."""
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as d:
        eras = np.array([era_of(isrc_year(str(i))) or "unknown" for i in d["isrc"]])
        out = {}
        for e in eras_wanted:
            rows = _sample(np.flatnonzero(eras == e))
            if len(rows):
                out[f"DISCO {e}"] = (np.asarray(d["vectors"][rows], dtype=np.float32), [str(a) for a in d["artist"][rows]])
    return out


def groups(store) -> dict:
    """{name: (vectors, artists)} for MPD eras (catalog rows) and DISCO eras (extension + control)."""
    eras = load_eras(store=store)["era_isrc"]
    lab = np.array([eras.get(k, "unknown") if isinstance(eras.get(k), str) else "unknown" for k in store.keys])
    out = {}
    for e in (*IN_WINDOW, "2018+"):
        rows = _sample(np.flatnonzero(np.isin(lab, POST_2017) if e == "2018+" else lab == e))
        out[f"MPD {e}"] = (store.vectors[rows], [store.artists[r] for r in rows])
    root = data_path("post2017")
    out.update(_disco(root / "control" / "clap.npz", IN_WINDOW))
    out.update(_disco(root / "clap.npz", POST_2017))
    return out


def probe_auc(a, b, seed=SEED) -> dict:
    """5-fold CV AUC of a logistic regression separating a from b (balanced by subsampling)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    n = min(len(a), len(b))
    rng = np.random.default_rng(seed)
    x = np.concatenate([a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]])
    y = np.r_[np.ones(n), np.zeros(n)]
    s = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), x, y, cv=5, scoring="roc_auc")
    return {"mean": float(s.mean()), "lo": float(s.min()), "hi": float(s.max()), "n": int(2 * n), "ci": "fold range"}


def nn_cosine(index, q) -> np.ndarray:
    """Cosine to the nearest catalog row with cos <= DUP (near-duplicates = same recording, incl. itself)."""
    sims, _ = index.search(np.ascontiguousarray(q, dtype=np.float32), K)
    masked = np.where(sims > DUP, -np.inf, sims)
    return masked.max(axis=1)


def spread(v, seed=SEED, pairs=200_000) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(v), pairs), rng.integers(0, len(v), pairs)
    keep = i != j
    return float(np.einsum("ij,ij->i", v[i[keep]], v[j[keep]]).mean())


def _unit(x):
    return x / np.linalg.norm(x)


def run(sh) -> dict:
    import faiss
    store = sh.store("full")
    g = groups(store)
    index = faiss.IndexFlatIP(store.vectors.shape[1])
    index.add(np.ascontiguousarray(store.vectors, dtype=np.float32))
    cents = {k: _unit(v.mean(0)) for k, (v, _) in g.items()}
    res = {"n_per_group": N, "dup_threshold": DUP, "groups": {}}
    for k, (v, artists) in g.items():
        nn = nn_cosine(index, v)
        ok = np.isfinite(nn)
        res["groups"][k] = {
            "n": int(len(v)),
            "centroid_cos_to_ref": float(cents[k] @ cents[REF]),
            "probe_auc_vs_ref": probe_auc(v, g[REF][0]) if k != REF else None,
            "probe_auc_vs_disco_ref": (probe_auc(v, g[DISCO_REF][0])
                                       if k.startswith("DISCO") and k != DISCO_REF and DISCO_REF in g else None),
            "nn_cosine": boot_stat(nn[ok], [a for a, o in zip(artists, ok) if o]),
            "spread": spread(v)}
    res["centroid_cos"] = {a: {b: float(cents[a] @ cents[b]) for b in cents} for a in cents}
    res["answer"] = _answer(res)
    res["figures"] = _figures(res)
    write_json("embedding_drift", res)
    write_md("embedding_drift", _markdown(res))
    return res


def _answer(res) -> str:
    G = res["groups"]
    get = lambda k, f: G.get(k, {}).get(f)
    parts = [f"Probe AUC vs {REF}: " + ", ".join(f"{k} {get(k, 'probe_auc_vs_ref')['mean']:.2f}"
                                                 for k in G if get(k, "probe_auc_vs_ref"))]
    if DISCO_REF in G:
        parts.append(f"selection-matched (vs {DISCO_REF}): " + ", ".join(
            f"{k} {get(k, 'probe_auc_vs_disco_ref')['mean']:.2f}" for k in G if get(k, "probe_auc_vs_disco_ref")))
    parts.append("nearest-catalog cosine: " + ", ".join(f"{k} {G[k]['nn_cosine']['mean']:.3f}" for k in G))
    return "; ".join(parts) + "."


def _figures(res) -> dict:
    G = res["groups"]
    series = {f"vs {REF} (all groups)": {k: G[k]["probe_auc_vs_ref"] for k in G if G[k]["probe_auc_vs_ref"]}}
    if any(G[k]["probe_auc_vs_disco_ref"] for k in G):
        series[f"vs {DISCO_REF} (same source)"] = {k: G[k]["probe_auc_vs_disco_ref"] for k in G
                                                   if G[k]["probe_auc_vs_disco_ref"]}
    grouped_bars("embedding_drift_auc", series, list(G), "How separable is each group's CLAP audio from 2014-17 songs?",
                 "linear-probe AUC (0.5 = indistinguishable)", ylim=(0.5, 1.0))
    names = list(res["centroid_cos"])
    heatmap_figure("embedding_drift_centroids", [[res["centroid_cos"][a][b] for b in names] for a in names], names, names,
                   "Centroid cosine between groups", "cosine", digits=3)
    return {"embedding_drift_auc": "5-fold linear-probe AUC separating each group's CLAP audio vectors from MPD 2014-17 "
                                   f"(and, for LAION-DISCO groups, from DISCO 2014-17, which holds song source fixed); "
                                   "whiskers = range over folds.",
            "embedding_drift_centroids": "Cosine between group centroids of CLAP audio vectors (MPD catalog rows and "
                                         "LAION-DISCO songs, by ISRC era)."}


def _markdown(res) -> str:
    G = res["groups"]
    auc = lambda s: "-" if s is None else f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"
    rows = [[k, G[k]["n"], f"{G[k]['centroid_cos_to_ref']:.4f}", auc(G[k]["probe_auc_vs_ref"]),
             auc(G[k]["probe_auc_vs_disco_ref"]), fmt(G[k]["nn_cosine"]), f"{G[k]['spread']:.3f}"] for k in G]
    names = list(res["centroid_cos"])
    return "\n".join([
        "# Embedding drift: where newer songs sit in CLAP audio space", "",
        f"Groups by ISRC era, up to {res['n_per_group']:,} songs each. MPD = full catalog rows; DISCO = LAION-DISCO-12M "
        "songs not in MPD, same Deezer-preview + pinned-CLAP pipeline (pre-2018 from the control sample of dropped "
        "out_of_era candidates, 2018+ from the post-2017 extension). "
        + ("" if DISCO_REF in G else "**The pre-2018 DISCO control is not embedded yet, so era and selection are "
                                     "confounded in every DISCO row.** ") +
        "DISCO-vs-DISCO holds selection fixed; "
        "MPD-vs-DISCO mixes era with selection (2017 playlist popularity vs YouTube Music play counts). Probe AUC: "
        "5-fold logistic regression, range over folds (0.5 = indistinguishable). NN cosine: nearest full-catalog "
        f"row with cosine <= {res['dup_threshold']} (drops the song itself and other copies), artist-group bootstrap "
        "CIs. Spread: mean pairwise cosine within the group.", "",
        md_table(["group", "n", f"centroid cos to {REF}", f"probe AUC vs {REF}", f"probe AUC vs {DISCO_REF}",
                  "NN cosine to catalog", "spread"], rows), "",
        "## Centroid cosine between groups", "",
        md_table(["", *names], [[a, *(f"{res['centroid_cos'][a][b]:.4f}" for b in names)] for a in names])])
