"""Recording keys for YTM video ids, by the keyer `evaluation.ytm_test` uses for hidden/seed songs."""
import json
from contextlib import closing
from pathlib import Path

from autoresearch.paths import data_path
from evaluation.recordings import recording_key
from evaluation.ytm_test import DATASET, LOOKUP, REFERENCES, song_key
from evaluation_app.retrieval_service import readonly

REPO = Path(__file__).resolve().parents[1]   # default dataset/references resolve here, not against the CWD


def key_input_files(root, dataset=None, references=None, deezer_map=None, lookup=None) -> list[Path]:
    """Every file that decides `video_keys` (so catalog hashes can cover them)."""
    return [Path(deezer_map or root / "ytm-eval" / "deezer_map.json"), Path(lookup or root / Path(*LOOKUP)),
            Path(dataset or REPO / DATASET), Path(references or REPO / REFERENCES)]


def _tracks(dataset, references):
    """video_id -> track dict for every song the YTM adapter keys (seeds, held-out, reference pools)."""
    out = {}
    for e in json.loads(Path(dataset).read_text())["examples"]:
        for t in e["seed_tracks"] + e["held_out_tracks"]:
            out.setdefault(t["video_id"], t)
    for p in json.loads(Path(references).read_text())["prompts"]:
        for s in p["song_support"].values():
            out.setdefault(s["track"]["video_id"], s["track"])
    return out


def video_keys(vids, store, data=None, *, dataset=None, references=None, deezer_map=None, lookup=None) -> dict:
    """video_id -> recording key via `ytm_test.song_key` against `store` (use the FULL catalog, as ytm_test does).

    Videos absent from the dataset/reference metadata fall back to the Deezer ISRC key, else yt:<vid>
    (no title/artist catalog match, so they may key differently from song_key).
    """
    root = data_path() if data is None else Path(data)
    deezer_f, lookup_f, dataset_f, refs_f = key_input_files(root, dataset, references, deezer_map, lookup)
    deezer = json.loads(deezer_f.read_text())
    tracks = _tracks(dataset_f, refs_f)
    with closing(readonly(lookup_f)) as db:
        out = {}
        for v in vids:
            if v in tracks:
                out[v] = song_key(tracks[v], deezer, db, store)
            else:
                d = deezer.get(v)
                out[v] = (d and d.get("status") == "matched" and recording_key(d, "")) or "yt:" + v
    return out
