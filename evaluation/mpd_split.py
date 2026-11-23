"""Build the MPD dev/test split and the `mpd-sub` experiment subset.

CLI: python -m evaluation.mpd_split --out $MLIP_DATA/splits/v1
"""
import argparse
import json
import random
import sqlite3
from pathlib import Path

from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
from evaluation.examples import Example, load_examples, save_examples
from evaluation.catalog_store import train_occurrences
from evaluation.mpd_playlists import Playlist, iter_playlists
from evaluation.recordings import recording_key
from spotify.src.mpd import normalise

SEED = 20261122


def _title_ok(name: str) -> bool:
    n = normalise(name)
    return len(n) >= 2 and not n.isdigit()


def _eligible(p: Playlist, catalog_ids, min_len, min_covered) -> bool:
    return (len(p.track_ids) >= min_len and _title_ok(p.name)
            and len(catalog_ids.intersection(p.track_ids)) >= min_covered)


def _examples(p: Playlist, split, catalog_ids, key_of, seed_sizes) -> list[Example]:
    key = lambda t: key_of.get(t, "mpd:" + t)
    distinct = list(dict.fromkeys(p.track_ids))
    covered = [t for t in distinct if t in catalog_ids]
    out = []
    for n in seed_sizes:
        seeds = covered[:n]
        seed_set = set(seeds)
        seed_keys = tuple(key(t) for t in seeds)
        rest = [t for t in distinct if t not in seed_set]
        hidden = frozenset(key(t) for t in rest) - set(seed_keys)
        reachable = sum(1 for t in rest if t in catalog_ids and key(t) not in seed_keys)
        out.append(Example(f"{split}:{p.pid}:{n}", split, p.name, tuple(seeds), seed_keys, hidden,
                           {"pid": p.pid, "n_seeds": n, "reachable": reachable, "title": p.name}))
    return out


def build_split(archive, catalog_ids: set[str], key_of: dict[str, str], *, n_dev=2000,
                n_test=2000, seed_sizes=(5, 20), min_len=30, min_covered=25, seed=SEED) -> dict:
    """Pass 1 keeps only eligible pids (memory-light); pass 2 materialises the chosen ones."""
    pids = [p.pid for p in iter_playlists(archive) if _eligible(p, catalog_ids, min_len, min_covered)]
    random.Random(seed).shuffle(pids)
    dev, test = pids[:n_dev], pids[n_dev:n_dev + n_test]
    role = {**{p: "mpd-dev" for p in dev}, **{p: "mpd-test" for p in test}}
    built = {"mpd-dev": {}, "mpd-test": {}}
    for p in iter_playlists(archive):
        if p.pid in role:
            built[role[p.pid]][p.pid] = _examples(p, role[p.pid], catalog_ids, key_of, seed_sizes)
    flat = lambda split, order: [e for pid in order for e in built[split][pid]]
    return {"dev": flat("mpd-dev", dev), "test": flat("mpd-test", test),
            "exclude_pids": sorted(dev + test)}


def need_set(examples, key_rows: dict[str, list[str]]) -> set[str]:
    """Catalog rows that a seed or hidden key of any given example maps to (plus seed_ids)."""
    need = set()
    for e in examples:
        need.update(e.seed_ids)
        for k in (*e.seed_keys, *e.hidden_keys):
            need.update(key_rows.get(k, ()))
    return need


def popularity_deciles(catalog_ids, occ) -> dict[str, int]:
    """Full-catalog popularity decile (0 = least popular) of each id, ranked by (occurrences, id)."""
    ranked = sorted(catalog_ids, key=lambda i: (occ.get(i, 0), i))
    return {i: min(9, n * 10 // len(ranked)) for n, i in enumerate(ranked)}


def decile_hist(ids, catalog_ids, occ, deciles=None) -> list[int]:
    """Counts of `ids` per popularity decile of the full catalog (rank by (occurrences, id))."""
    deciles = deciles or popularity_deciles(catalog_ids, occ)
    hist = [0] * 10
    for i in ids:
        hist[deciles[i]] += 1
    return hist


def _quotas(weights, n) -> list[int]:
    """Split n proportionally to weights (largest remainder, ties to the lower decile)."""
    total = sum(weights)
    raw = [n * w / total for w in weights]
    q = [int(x) for x in raw]
    for d in sorted(range(len(q)), key=lambda d: (q[d] - raw[d], d))[:n - sum(q)]:
        q[d] += 1
    return q


def _fill(quota, avail) -> list[int]:
    """Cap each decile's quota at its available rows; move every shortfall to the nearest deciles
    with spare rows (distance 1, 2, ...; the lower neighbour before the upper one)."""
    take = [min(q, a) for q, a in zip(quota, avail)]
    for d in range(10):
        short = quota[d] - take[d]
        for dist in range(1, 10):
            for nb in (d - dist, d + dist):
                if short and 0 <= nb < 10:
                    extra = min(short, avail[nb] - take[nb])
                    take[nb] += extra
                    short -= extra
    return take


def build_subset(examples, key_rows: dict[str, list[str]], occ: dict[str, int], *,
                 target_total=100_000, seed=SEED) -> list[str]:
    """mpd-sub = need-set + popularity-stratified distractors, sorted.

    `examples` must include mpd-dev, mpd-test and ytm-test so every evaluated song is reachable.
    `occ` is TRAIN-ONLY popularity (`catalog_store.train_occurrences`). Distractors fill the subset to
    target_total (none if the need-set is already larger) and are drawn per full-catalog popularity
    decile in proportion to the need-set's decile mix, from that decile's non-need rows, so
    popularity does not reveal need-set membership. A decile without enough non-need rows gives all
    of them and its shortfall moves to the nearest deciles (`_fill`). Seeded and deterministic.
    """
    need = need_set(examples, key_rows)
    catalog = sorted({i for rows in key_rows.values() for i in rows} | need)
    deciles = popularity_deciles(catalog, occ)
    pools = [[] for _ in range(10)]
    for i in catalog:
        if i not in need:
            pools[deciles[i]].append(i)
    n = max(0, min(target_total - len(need), sum(map(len, pools))))
    weights = decile_hist(need, catalog, occ, deciles) if need else [len(p) for p in pools]
    take = _fill(_quotas(weights, n), [len(p) for p in pools])
    rng = random.Random(seed)
    chosen = [i for pool, k in zip(pools, take) for i in rng.sample(pool, k)]
    return sorted(need | set(chosen))


def subset_stats(sub, need, catalog_ids, occ) -> dict:
    """Decile histograms of need-set and distractors and the max absolute gap in decile shares."""
    deciles = popularity_deciles(catalog_ids, occ)
    nh = decile_hist(need, catalog_ids, occ, deciles)
    dh = decile_hist(set(sub) - set(need), catalog_ids, occ, deciles)
    share = lambda h: [x / (sum(h) or 1) for x in h]
    return {"need_set_decile_hist": nh, "distractor_decile_hist": dh,
            "max_abs_share_diff": max(abs(a - b) for a, b in zip(share(nh), share(dh)))}


def _load_lookup(lookup_sqlite: Path):
    con = sqlite3.connect(f"file:{lookup_sqlite}?mode=ro", uri=True)
    try:
        return {i: recording_key({"isrc": isrc}, "mpd:" + i)
                for i, isrc in con.execute("SELECT id, isrc FROM tracks")}
    finally:
        con.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--archive", type=Path, default=data_path("mpd", "archive.zip"))
    ap.add_argument("--n-dev", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--target-total", type=int, default=100_000, help="mpd-sub size when the need-set is smaller")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    ids = json.loads(data_path("serving", "index", "catalog.json").read_text())
    key_of = _load_lookup(data_path("serving", "evaluation-app-lookup.sqlite"))
    key_of = {i: key_of.get(i, "mpd:" + i) for i in ids}
    split = build_split(a.archive, set(ids), key_of, n_dev=a.n_dev, n_test=a.n_test, seed=a.seed)
    key_rows = {}
    for i in ids:
        key_rows.setdefault(key_of[i], []).append(i)
    ytm_path = a.out / "ytm-test.jsonl"
    if not ytm_path.exists():
        raise SystemExit(f"{ytm_path} not found: run `python -m evaluation.ytm_test --out {a.out}` first")
    ytm = load_examples(ytm_path)
    counts = {name: {str(n): sum(1 for e in split[name] if e.meta["n_seeds"] == n) for n in (5, 20)}
              for name in ("dev", "test")}
    a.out.mkdir(parents=True, exist_ok=True)
    save_examples(split["dev"], a.out / "mpd-dev.jsonl")
    save_examples(split["test"], a.out / "mpd-test.jsonl")
    (a.out / "exclude_pids.json").write_text(json.dumps(split["exclude_pids"]))
    split_files = ["mpd-dev.jsonl", "mpd-test.jsonl", "exclude_pids.json"]
    # Stage 1 SPLITS.json lets train_occurrences verify the new exclude list before counting.
    (a.out / "SPLITS.json").write_text(json.dumps({"files": {f: file_hash(a.out / f) for f in split_files}}))
    occ_arr = train_occurrences(ids, archive=a.archive, splits_dir=a.out)
    occ = dict(zip(ids, occ_arr.tolist()))
    all_ex = split["dev"] + split["test"] + ytm
    sub = build_subset(all_ex, key_rows, occ, target_total=a.target_total, seed=a.seed)
    need = need_set(all_ex, key_rows)
    (a.out / "mpd-sub.json").write_text(json.dumps(sub))
    files = split_files + ["mpd-sub.json"]
    (a.out / "SPLITS.json").write_text(json.dumps({
        "files": {f: file_hash(a.out / f) for f in files},
        "inputs": {"ytm-test.jsonl": file_hash(ytm_path)},
        "counts": counts,
        "subset": {"size": len(sub), "need_set": len(need), "distractors": len(set(sub) - need),
                   "popularity": "train-only occurrences (cache/occurrences-train.npy)",
                   "distractors_drawn": "per full-catalog popularity decile, in the need-set's decile mix",
                   **subset_stats(sub, need, ids, occ)},
        "params": {"n_dev": a.n_dev, "n_test": a.n_test, "target_total": a.target_total,
                   "seed": a.seed, "seed_sizes": [5, 20], "min_len": 30, "min_covered": 25,
                   "archive": str(a.archive)}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
