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
from evaluation.examples import Example, save_examples
from evaluation.mpd_playlists import Playlist, iter_playlists, occurrences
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


def build_subset(examples, key_rows: dict[str, list[str]], occ: dict[str, int], *,
                 n_distractors=60000, seed=SEED) -> list[str]:
    """All seed/hidden catalog IDs plus equal per-popularity-decile random distractors."""
    need = set()
    for e in examples:
        need.update(e.seed_ids)
        for k in e.hidden_keys:
            need.update(key_rows.get(k, ()))
    catalog = sorted({i for rows in key_rows.values() for i in rows} | need)
    ranked = sorted(catalog, key=lambda i: (occ.get(i, 0), i))
    size, rng = len(ranked) / 10, random.Random(seed)
    picked = set(need)
    for d in range(10):
        pool = [i for i in ranked[round(d * size):round((d + 1) * size)] if i not in need]
        picked.update(rng.sample(pool, min(n_distractors // 10, len(pool))))
    return sorted(picked)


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
    ap.add_argument("--n-distractors", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    ids = json.loads(data_path("serving", "index", "catalog.json").read_text())
    key_of = _load_lookup(data_path("serving", "evaluation-app-lookup.sqlite"))
    key_of = {i: key_of.get(i, "mpd:" + i) for i in ids}
    split = build_split(a.archive, set(ids), key_of, n_dev=a.n_dev, n_test=a.n_test, seed=a.seed)
    key_rows = {}
    for i in ids:
        key_rows.setdefault(key_of[i], []).append(i)
    occ = occurrences(data_path("mpd", "catalog.sqlite"))
    sub = build_subset(split["dev"] + split["test"], key_rows, occ,
                       n_distractors=a.n_distractors, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    save_examples(split["dev"], a.out / "mpd-dev.jsonl")
    save_examples(split["test"], a.out / "mpd-test.jsonl")
    (a.out / "exclude_pids.json").write_text(json.dumps(split["exclude_pids"]))
    (a.out / "mpd-sub.json").write_text(json.dumps(sub))
    files = ["mpd-dev.jsonl", "mpd-test.jsonl", "exclude_pids.json", "mpd-sub.json"]
    (a.out / "SPLITS.json").write_text(json.dumps({
        "files": {f: file_hash(a.out / f) for f in files},
        "params": {"n_dev": a.n_dev, "n_test": a.n_test, "n_distractors": a.n_distractors,
                   "seed": a.seed, "seed_sizes": [5, 20], "min_len": 30, "min_covered": 25,
                   "archive": str(a.archive)}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
