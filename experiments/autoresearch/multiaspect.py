"""Multi-aspect dev split: two MPD-dev playlists with different titles (e.g. "hindi" + "morning commute")
merged into one example whose request (local LLM, titles only) asks for songs fitting both, and whose
ground truth is the union of both playlists' hidden songs (`meta.parts` keeps each side's songs).

Why: single-title rewrites (`freetext`) carry one idea, so they reward routing a request to one title
fragment. Here a method that serves only one aspect still scores on the union, so also report
`aspect_coverage` (share of examples whose top-k hits both playlists).

Pairing: only titles kept by the single-title rewrite (musical intent); each playlist used once; titles
must differ after normalisation and share no word; both titles in the held-out title buckets
(`title_buckets.HELDOUT`) or both outside, so `compare --title-buckets 0,1` gives a title-out slice.
The LLM replies SKIP for pairs that mean the same thing or contradict; those playlists are re-paired in
later rounds. Rewrites are cached (`freetext` cache format), so the split rebuilds without the LLM.

CLI (server: `local-llm start gemma`):
  python -m experiments.autoresearch.multiaspect --source mpd-dev --out mpd-dev-multi
  python -m experiments.autoresearch.multiaspect --coverage RUN_ID [RUN_ID ...]
"""
import argparse
import json
import random

from autoresearch.paths import data_path
from evaluation.run import HELD_OUT
from experiments.autoresearch import freetext as F
from experiments.autoresearch.methods.title import normalize
from experiments.autoresearch.title_buckets import HELDOUT, in_buckets

PROMPT_VERSION = "m1"
USER = '''Two playlist titles: "{a}" and "{b}"
Write one request (8 to 30 words) that a listener might type into a music app to get songs that fit both titles at once.
Rules:
- Say both intents in your own natural words, as one full request.
- Do not invent artists, songs, genres or eras the titles do not suggest; keep proper names (artists, places, languages, holidays) as they are.
- If the two titles mean nearly the same thing, contradict each other, or either gives no musical intent, reply SKIP.
Reply with only the request, or SKIP.'''
ROUNDS = 3


def pair_key(a: str, b: str) -> str:
    return json.dumps([a, b], ensure_ascii=False)


def build_pair_messages(key: str) -> list[dict]:
    a, b = json.loads(key)
    return [{"role": "system", "content": F.SYSTEM}, {"role": "user", "content": USER.format(a=a, b=b)}]


def eligible(a: str, b: str) -> bool:
    """Different normalised titles with no word in common."""
    na, nb = normalize(a), normalize(b)
    return bool(na) and bool(nb) and na != nb and not set(na.split()) & set(nb.split())


def cache_path(model: str):
    return data_path("freetext", f"pairs-{PROMPT_VERSION}-{model}.jsonl")


def pair_pids(titles: dict, complete, path, seed=0, rounds=ROUNDS) -> list[tuple]:
    """[(pid_a, pid_b, request)]: disjoint pairs within each side of HELDOUT, deterministic given `seed`
    and the cache. Each round shuffles the unpaired pids and proposes consecutive eligible pairs."""
    rng = random.Random(seed)
    out = []
    for side in (True, False):
        pool = sorted(p for p, t in titles.items() if in_buckets(t, HELDOUT) == side)
        for _ in range(rounds):
            rng.shuffle(pool)
            cand = [(pool[i], pool[i + 1]) for i in range(0, len(pool) - 1, 2)
                    if eligible(titles[pool[i]], titles[pool[i + 1]])]
            reqs = F.rewrite_titles([pair_key(titles[a], titles[b]) for a, b in cand], complete, path,
                                    messages=build_pair_messages, version=PROMPT_VERSION)
            done = set()
            for a, b in cand:
                req = reqs[pair_key(titles[a], titles[b])]
                if req is not None:
                    out.append((a, b, req))
                    done |= {a, b}
            pool = sorted(p for p in pool if p not in done)
    return out


def _dedupe(xs):
    return list(dict.fromkeys(xs))


def make_pair_examples(rows: list[dict], pairs, split: str) -> list[dict]:
    """One merged example per pair and n_seeds variant present for both playlists: request prompt,
    concatenated seeds, union of hidden songs; `meta.parts` holds each playlist's hidden keys.
    The group is the pair (`source_example_id`), and no pid is kept."""
    by = {(r["meta"]["pid"], r["meta"]["n_seeds"]): r for r in rows}
    out = []
    for a, b, req in pairs:
        for n in sorted({n for (p, n) in by if p == a}):
            ra, rb = by.get((a, n)), by.get((b, n))
            if ra is None or rb is None:
                continue
            out.append({"example_id": f"{split}:{a}+{b}:{n}", "split": split, "prompt": req,
                        "seed_ids": ra["seed_ids"] + rb["seed_ids"], "seed_keys": ra["seed_keys"] + rb["seed_keys"],
                        "hidden_keys": _dedupe(ra["hidden_keys"] + rb["hidden_keys"]),
                        "meta": {"n_seeds": n, "source_example_id": f"pair:{a}+{b}",
                                 "titles": [ra["meta"]["title"], rb["meta"]["title"]],
                                 "parts": [ra["hidden_keys"], rb["hidden_keys"]],
                                 "rewrite_version": PROMPT_VERSION}})
    return out


def aspect_coverage(predictions: dict, rows: list[dict], k: int) -> dict:
    """Over examples in both: share whose top-k (seeds excluded) hits both playlists / only one, and
    mean min / max per-playlist recall@k. A method that serves one aspect has max >> min."""
    both = one = 0
    mins, maxs = [], []
    for r in rows:
        if r["example_id"] not in predictions:
            continue
        top = set(predictions[r["example_id"]][:k])
        seeds = set(r["seed_keys"])
        rec = []
        for part in r["meta"]["parts"]:
            rel = set(part) - seeds
            rec.append(len(top & rel) / len(rel) if rel else 0.0)
        hits = [x > 0 for x in rec]
        both += all(hits)
        one += any(hits) and not all(hits)
        mins.append(min(rec))
        maxs.append(max(rec))
    n = len(mins)
    return {"n": n, "both_hit": both / max(n, 1), "one_side_only": one / max(n, 1),
            "min_recall": sum(mins) / max(n, 1), "max_recall": sum(maxs) / max(n, 1)}


def _read(path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def coverage_report(run_ids, ks=(10, 50), buckets=None) -> list[dict]:
    """aspect_coverage per run (on its own split), optionally only pairs whose titles are all in buckets."""
    out = []
    for rid in run_ids:
        d = data_path("autoresearch", "runs") / rid
        cfg = json.loads((d / "config.json").read_text())
        rows = _read(data_path("splits", "v1", f"{cfg['split']}.jsonl"))
        if buckets is not None:
            rows = [r for r in rows if all(in_buckets(t, buckets) for t in r["meta"]["titles"])]
        preds = json.loads((d / "predictions.json").read_text())
        out.append({"run": cfg.get("name", rid), **{f"@{k}": aspect_coverage(preds, rows, k) for k in ks}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="mpd-dev")
    ap.add_argument("--out", default="mpd-dev-multi")
    ap.add_argument("--model", default="gemma", help="local-llm model name (also the cache key)")
    ap.add_argument("--url", default=F.URL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coverage", nargs="+", metavar="RUN_ID", help="print aspect coverage of runs instead")
    ap.add_argument("--heldout-only", action="store_true", help="with --coverage: title buckets 0,1 pairs only")
    a = ap.parse_args(argv)
    if a.coverage:
        for r in coverage_report(a.coverage, buckets=HELDOUT if a.heldout_only else None):
            print(json.dumps(r))
        return
    if a.source in HELD_OUT or a.out in HELD_OUT or a.source == a.out:
        raise SystemExit(f"refusing --source {a.source} / --out {a.out} (held-out or identical)")
    rows = _read(data_path("splits", "v1", f"{a.source}.jsonl"))
    rows = [r for r in rows if r.get("prompt") is not None]
    complete = F._llm(a.model, a.url)
    distinct = sorted({r["meta"]["title"] for r in rows})
    single = F.rewrite_titles(distinct, complete, F.cache_path(a.model))      # musical-intent filter (cached)
    titles = {r["meta"]["pid"]: r["meta"]["title"] for r in rows if single.get(r["meta"]["title"])}
    pairs = pair_pids(titles, complete, cache_path(a.model), seed=a.seed)
    out_rows = make_pair_examples(rows, pairs, a.out)
    dst = data_path("splits", "v1", f"{a.out}.jsonl")
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    tmp.replace(dst)
    held = sum(in_buckets(titles[p], HELDOUT) for p, _, _ in pairs)
    print(json.dumps({"playlists": len(titles), "pairs": len(pairs), "heldout_title_pairs": held,
                      "examples": len(out_rows)}))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
