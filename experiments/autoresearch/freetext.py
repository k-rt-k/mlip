"""Free-text dev split: MPD-dev examples whose prompt (a playlist title) is rewritten by a local LLM
into the request a listener might type, with the playlist's hidden songs as ground truth.

The rewrite sees only the title (never songs or artists), so no answers leak into the request. Titles
without musical intent come back SKIP and their examples are dropped. Rewrites are cached per
(prompt version, model, title) under `$MLIP_DATA/freetext/`, so the split is rebuilt without the LLM.

CLI (start the server first: `local-llm start gemma`):
  python -m experiments.autoresearch.freetext --source mpd-dev --out mpd-dev-freetext
Held-out sources are refused. Original titles stay in `meta["title"]` (used by `compare --title-buckets`).
"""
import argparse
import json
from pathlib import Path

from autoresearch.paths import data_path
from evaluation.run import HELD_OUT
from experiments.autoresearch.methods.title import normalize

PROMPT_VERSION = "v1"
URL = "http://127.0.0.1:8080/v1/chat/completions"
SYSTEM = "You write the message a person would type into a music app to ask for a playlist."
USER = '''A listener made a playlist titled: "{title}"
Write one request (6 to 25 words) that this listener might type into a music app to get songs for this playlist.
Rules:
- Say the same intent in your own natural words, as a full request.
- Add a mood, activity or setting only if the title clearly implies it; do not invent artists, songs, genres or eras the title does not suggest.
- Do not repeat the title word for word; paraphrase it, but keep proper names (artists, places, languages, holidays) as they are.
- If the title gives no musical intent (a person's name, a date, a random word, an inside joke), reply SKIP.
Reply with only the request, or SKIP.'''
MAX_WORDS = 40


def build_messages(title: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(title=title)}]


def parse_reply(text: str) -> str | None:
    """First non-empty line without wrapping quotes; None for SKIP, empty or overlong replies."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    req = lines[0].strip().strip('"\'“”').strip()
    if not req or req.split()[0].upper().strip(".:-,") == "SKIP" or len(req.split()) > MAX_WORDS:
        return None
    return req


def verbatim(title: str, request: str) -> bool:
    """True when the normalised title appears as a whole-word span of the normalised request."""
    t, r = normalize(title), normalize(request)
    return bool(t) and f" {t} " in f" {r} "


def cache_path(model: str) -> Path:
    """Keyed by prompt version and the `--model` label (llama-server ignores the payload model name):
    bump PROMPT_VERSION when the prompt text changes and use a new label for new weights."""
    return data_path("freetext", f"rewrites-{PROMPT_VERSION}-{model}.jsonl")


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln) if ln.strip() else None
        except json.JSONDecodeError:   # truncated last line after a crash: regenerate that title
            print(f"warning: skipping unreadable cache line in {path}")
            continue
        if r:
            out[r["title"]] = r
    return out


def rewrite_titles(titles, complete, path: Path, messages=build_messages, version=PROMPT_VERSION) -> dict:
    """{title: request or None}; calls `complete(messages(title)) -> raw text` only for uncached titles
    and appends each result to the cache file as it arrives. `messages`/`version` let other builders
    (e.g. `multiaspect`) reuse the cache with their own prompt and string keys."""
    cache = load_cache(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for t in titles:
            if t in cache:
                continue
            raw = complete(messages(t))
            cache[t] = {"title": t, "raw": raw, "request": parse_reply(raw), "version": version}
            f.write(json.dumps(cache[t], ensure_ascii=False) + "\n")
            f.flush()
    return {t: cache[t]["request"] for t in titles}


def make_examples(rows: list[dict], rewrites: dict, split: str) -> list[dict]:
    """Copies of split rows with the prompt replaced by the rewrite of `meta.title` (or the prompt);
    rows whose title was skipped are dropped. Ids and every other field are kept."""
    out = []
    for r in rows:
        title = r.get("meta", {}).get("title") or r["prompt"]
        req = rewrites.get(title)
        if r.get("prompt") is None or req is None:
            continue
        out.append({**r, "split": split, "prompt": req,
                    "meta": {**r.get("meta", {}), "title": title, "rewrite_version": PROMPT_VERSION}})
    return out


def summary(rewrites: dict, rows_in: int, rows_out: int) -> dict:
    kept = {t: q for t, q in rewrites.items() if q is not None}
    return {"titles": len(rewrites), "kept_titles": len(kept), "skipped_titles": len(rewrites) - len(kept),
            "verbatim_title_share": round(sum(verbatim(t, q) for t, q in kept.items()) / max(len(kept), 1), 3),
            "examples_in": rows_in, "examples_out": rows_out}


def _llm(model: str, url: str):
    import requests

    def complete(messages):
        payload = {"model": model, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": 80,
                   "chat_template_kwargs": {"enable_thinking": False}}
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""
    return complete


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="mpd-dev")
    ap.add_argument("--out", default="mpd-dev-freetext")
    ap.add_argument("--model", default="gemma", help="local-llm model name (also the cache key)")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args(argv)
    if a.source in HELD_OUT or a.out in HELD_OUT or a.source == a.out:
        raise SystemExit(f"refusing --source {a.source} / --out {a.out} (held-out or identical)")
    src = data_path("splits", "v1", f"{a.source}.jsonl")
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    titles = sorted({r.get("meta", {}).get("title") or r["prompt"] for r in rows if r.get("prompt") is not None})
    rewrites = rewrite_titles(titles, _llm(a.model, a.url), cache_path(a.model))
    out_rows = make_examples(rows, rewrites, a.out)
    dst = data_path("splits", "v1", f"{a.out}.jsonl")
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    tmp.replace(dst)
    print(json.dumps(summary(rewrites, len(rows), len(out_rows))))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
