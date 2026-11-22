"""Adapt the frozen YouTube Music test inputs to common `Example`s keyed by recording.

CLI: python -m evaluation.ytm_test --out $MLIP_DATA/splits/v1/ytm-test.jsonl
"""
import argparse
import json
from contextlib import closing
from pathlib import Path

from autoresearch.paths import data_path
from evaluation.catalog_store import CatalogStore, load_catalog, load_direct_seed_vectors
from evaluation.examples import Example, save_examples
from evaluation.recordings import recording_key
from evaluation_app.retrieval_service import match_track, readonly

YTM = Path("data/youtube_music")
DATASET = YTM / "partial_examples/v3/dataset.json"
PROMPTS = YTM / "partial_examples/v3/prompt_inputs.json"
REFERENCES = YTM / "references/v2/reference_pools.json"
LOOKUP = ("serving", "evaluation-app-lookup.sqlite")


def song_key(track, deezer, db, store) -> str:
    """Deezer ISRC (matched) > title/artist/duration catalog match > yt:<video_id>."""
    vid = track["video_id"]
    d = deezer.get(vid)
    if d and d.get("status") == "matched":
        key = recording_key(d, "")
        if key:
            return key
    m = match_track(db, track["title"], tuple(track["artists"]), track.get("duration_seconds"))
    # Use the store's normalised key so malformed/hyphenated catalog ISRCs still line up.
    return store.keys[store.row_of[m[1]]] if m else "yt:" + vid


def _example(eid, prompt, seeds, hidden, n_seeds, source, store, keyer, rows_of, present):
    seed_keys = tuple(keyer(t) for t in seeds)
    hidden_keys = frozenset(keyer(t) for t in hidden)
    seed_ids = tuple(dict.fromkeys(store.ids[r] for k in seed_keys for r in rows_of.get(k, ())))
    meta = {"n_seeds": n_seeds, "seed_video_ids": [t["video_id"] for t in seeds], "source_example_id": source,
            "reachable": len(hidden_keys & present),
            "video_ids": {"seeds": [t["video_id"] for t in seeds],
                          "hidden": [t["video_id"] for t in hidden]}}
    return Example(eid, "ytm-test", prompt, seed_ids, seed_keys, hidden_keys, meta)


def build_ytm_examples(store: CatalogStore, *, dataset=DATASET, prompts=PROMPTS, references=REFERENCES,
                       deezer_map=None, lookup=None) -> list[Example]:
    deezer = json.loads(Path(deezer_map or data_path("ytm-eval", "deezer_map.json")).read_text())
    prompt_of = {p["source_example_id"]: p["prompt"]
                 for p in json.loads(Path(prompts).read_text())["examples"]}
    rows_of: dict[str, list[int]] = {}
    for r, k in enumerate(store.keys):
        rows_of.setdefault(k, []).append(r)
    present = set(store.keys)
    out = []
    with closing(readonly(lookup or data_path(*LOOKUP))) as db:
        keyer = lambda t: song_key(t, deezer, db, store)
        for e in json.loads(Path(dataset).read_text())["examples"]:
            out.append(_example(f"ytm:{e['example_id']}", prompt_of[e["source_example_id"]],
                                e["seed_tracks"], e["held_out_tracks"], e["seed_count"],
                                e["source_example_id"], store, keyer, rows_of, present))
        for p in json.loads(Path(references).read_text())["prompts"]:
            pool = [s["track"] for s in p["song_support"].values()]
            out.append(_example(f"ytm-prompt:{p['prompt_id']}", p["prompt"], [], pool, 0,
                                None, store, keyer, rows_of, present))
    return out


def reachability_summary(examples, direct=()) -> str:
    """Per group: hidden keys present in the catalog; seed examples with any seed vector
    (catalog row or direct CLAP vector for a video id in `direct`)."""
    groups: dict[str, list[Example]] = {}
    for e in examples:
        label = "prompts" if e.example_id.startswith("ytm-prompt:") else f"seeds={e.meta['n_seeds']}"
        groups.setdefault(label, []).append(e)
    lines = []
    for label, es in sorted(groups.items()):
        reach = sum(e.meta["reachable"] for e in es)
        total = sum(len(e.hidden_keys) for e in es)
        seeded = sum(1 for e in es if e.seed_ids or any(v in direct for v in e.meta["seed_video_ids"]))
        lines.append(f"{label}: n={len(es)} hidden reachable {reach}/{total} ({reach / max(total, 1):.1%})"
                     + (f", examples with any seed vector {seeded}/{len(es)}" if label != "prompts" else ""))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    examples = build_ytm_examples(load_catalog("full"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print("sha256", save_examples(examples, a.out))
    print(reachability_summary(examples, load_direct_seed_vectors()))


if __name__ == "__main__":
    main()
