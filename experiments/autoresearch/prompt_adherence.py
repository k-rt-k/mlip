"""No-ground-truth prompt-adherence guardrail for stack title-path variants.

python -m experiments.autoresearch.prompt_adherence --configs A.yaml B.yaml [--n-descriptive 200]
    [--seed 0] [--k 10] --out results/autoresearch/adherence-<tag>.md

Runs each config on prompt-only examples (seeded descriptive prompts + prompts.txt) and reports route
counts, CLAP-based genre agreement@k, popularity, artist uniqueness and overlap with the first config,
plus the matched MPD title of each synthetic prompt. Reads no splits, run dirs or leaderboard.
"""
import argparse
from pathlib import Path

import numpy as np

from autoresearch.provenance import load_config
from evaluation.catalog_store import load_catalog
from evaluation.examples import Example
from evaluation.run import resolve_method
from evaluation.run_context import RunContext
from evaluation_app.stack_parity import GENRES, descriptive_prompts
from experiments.autoresearch.methods import stack as S
from experiments.autoresearch.methods import title as T

PROMPTS = Path(__file__).resolve().parents[2] / "prompts.txt"
NOTE = ("Genre agreement is CLAP-based (the audio vector's nearest genre text), so it is biased toward "
        "CLAP-heavy blends; it is a guardrail, not a selection criterion.")
MATCH_KEYS = ("title_exclude_buckets", "title_dup_sim", "title_min_sim", "title_min_clap", "title")


def genre_of(prompt: str) -> str | None:
    """The GENRES entry named in a descriptive prompt (longest match), else None."""
    hits = [g for g in GENRES if g in prompt]
    return max(hits, key=len) if hits else None


def genre_agreement(rows_by_ex, genre_by_ex, store_vectors, genre_vecs, k) -> float:
    """Share of top-k rows (over examples with a genre) whose argmax genre vector is the requested one."""
    hit = tot = 0
    for eid, g in genre_by_ex.items():
        rows = [r for r in rows_by_ex.get(eid, [])[:k] if r >= 0]
        if g is None or not rows:
            continue
        pred = np.argmax(np.asarray(store_vectors)[rows] @ np.asarray(genre_vecs).T, axis=1)
        hit += int((pred == GENRES.index(g)).sum())
        tot += len(rows)
    return hit / tot if tot else float("nan")


def overlap(a, b, k) -> float:
    """|top-k(a) & top-k(b)| / k for two row lists (ids >= 0)."""
    return len({r for r in a[:k] if r >= 0} & {r for r in b[:k] if r >= 0}) / k


def mean_overlap(rows, ref, k) -> float:
    return float(np.mean([overlap(rows[e], ref[e], k) for e in rows]))


def match_signature(cfg) -> str:
    """Hashable view of the options that change title matching (for deduping columns)."""
    return repr(sorted((k, cfg.get(k)) for k in MATCH_KEYS))


def build_examples(n, seed, synthetic) -> list[Example]:
    """Prompt-only examples: adh-d:<i> (descriptive) then adh-s:<i> (synthetic)."""
    def ex(eid, p):
        return Example(eid, "adherence", p, (), (), frozenset(), {})
    return ([ex(f"adh-d:{i}", p) for i, p in enumerate(descriptive_prompts(n, seed))]
            + [ex(f"adh-s:{i}", p) for i, p in enumerate(synthetic)])


def best_title(prompt, kind, idx, tc, ctx, dup=None) -> str | None:
    """The MPD title a prompt matched under route `kind` (exact/tfidf/semantic), else None."""
    n = T.normalize(prompt)
    if kind == "exact":
        return n
    if kind == "tfidf":
        vec, M = idx.tfidf()
        sims = (vec.transform([n]) @ M.T).toarray().ravel()
        if dup is not None:
            sims[sims >= dup] = 0
        return str(idx.uniq[idx.keep[int(np.argmax(sims))]]) if sims.max() > 0 else None
    if kind == "semantic":
        q = T.semantic_queries([n or prompt], ctx)
        ids, _ = idx.semantic_top([n], q, ctx, 1, tc.get("clap_min_count", 2), 0.0, dup)[0]
        return str(idx.uniq[ids[0]]) if len(ids) else None
    return None


def _run(path, examples):
    cfg = load_config(path)
    method = resolve_method(cfg["method"])
    store = load_catalog(cfg["catalog"])
    ctx = RunContext(store)
    rows = method(examples, store, cfg, ctx)
    kinds = S.title_match_kind(examples, store, cfg, ctx) if cfg["method"].endswith(":stack") else {}
    return cfg, store, ctx, rows, kinds


def _fmt(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.3f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--n-descriptive", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    synth = [ln.strip() for ln in PROMPTS.read_text().splitlines() if ln.strip()]
    examples = build_examples(a.n_descriptive, a.seed, synth)
    genres = {e.example_id: genre_of(e.prompt) for e in examples if e.example_id.startswith("adh-d:")}
    results, gvecs = [], None
    for path in a.configs:
        cfg, store, ctx, rows, kinds = _run(path, examples)
        if gvecs is None:
            gvecs = ctx.text_vectors([f"{g} music" for g in GENRES])
        results.append((Path(path).stem, cfg, store, ctx, rows, kinds))
    ref = results[0][4]
    head = ["config", "routes (all)", f"genre agr@{a.k}", "pop median@5", "artist uniq@5", f"overlap@{a.k}"]
    lines = [f"# Prompt adherence guardrail\n\n{NOTE}\n",
             f"{len(genres)} descriptive prompts (seed {a.seed}, chance genre agreement {1 / len(GENRES):.3f}), "
             f"{len(synth)} synthetic prompts. First config is the overlap reference.\n",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, cfg, store, ctx, rows, kinds in results:
        counts = {}
        for v in kinds.values():
            counts[v] = counts.get(v, 0) + 1
        top5 = [r[:5] for r in rows.values()]
        pop = float(np.median(np.concatenate([store.occurrences[[x for x in t if x >= 0]] for t in top5])))
        uniq = float(np.mean([len({store.artists[x] for x in t if x >= 0}) / max(len(t), 1) for t in top5]))
        ga = genre_agreement(rows, genres, store.vectors, gvecs, a.k)
        lines.append(f"| {name} | {counts or 'n/a'} | {_fmt(ga)} | {pop:.0f} | {_fmt(uniq)} | "
                     f"{_fmt(mean_overlap(rows, ref, a.k))} |")
    seen, cols = set(), []
    for r in results:
        sig = match_signature(r[1])
        if sig not in seen and r[5]:
            seen.add(sig)
            cols.append(r)
    lines += ["", "## Synthetic prompts: route and matched title", "",
              "| prompt | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for i, text in enumerate(synth):
        cells = []
        for name, cfg, store, ctx, rows, kinds in cols:
            kind = kinds[f"adh-s:{i}"]
            tc = S._title_cfg(cfg)
            idx = T._index(store, frozenset(cfg.get("title_exclude_buckets", ())))
            cells.append(f"{kind}: {best_title(text, kind, idx, tc, ctx, cfg.get('title_dup_sim'))}")
        lines.append(f"| {text} | " + " | ".join(cells) + " |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
