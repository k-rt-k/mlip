"""Parity check: new scorer vs the old evaluator on the seed-only CLAP ranking.

Reuses run_seed_only's ranking functions to get the old ranked lists, scores them with
evaluation.scoring on the pool catalog (keys yt:<video_id>), and asserts P@5 / Hit@5 /
NDCG@5 match results/seed_only_clap_v1.txt (per seed count and overall) to 4 decimals.

  uv run --group gpu python -m experiments.autoresearch.parity_seed_only [--data-root DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from autoresearch.paths import data_path
from evaluation.catalog_store import load_catalog
from evaluation.evaluate import load_dataset_ground_truth
from evaluation.examples import Example
from evaluation.metrics import calculate_all_metrics
from evaluation.scoring import score_example
from experiments.retrieval.playlist_data import (
    candidate_matrix, load_reference_candidate_ids, load_seed_inputs, load_video_embeddings, merge_embeddings)
from experiments.retrieval.playlist_model import mean_seed_vector, rank_candidates

# (metric, new-scorer name) -> stored (5 seeds, 20 seeds, overall) from results/seed_only_clap_v1.txt
STORED = {"precision@5": (0.1400, 0.0800, 0.1100),
          "hit_rate@5": (0.3500, 0.2000, 0.2750),
          "ndcg@5": (0.1442, 0.0881, 0.1161)}


def old_ranked_lists(repo: Path, data: Path):
    """{example_id: (seed ids, ranked video ids)} from the old seed-only pipeline."""
    pe = repo / "data/youtube_music/partial_examples/v3"
    inputs = load_seed_inputs(pe / "model_inputs.json")
    emb, _ = merge_embeddings([load_video_embeddings(data / "ytm-eval" / n)
                               for n in ("clap.npz", "seed-youtube-clap.npz")])
    ids, mat = candidate_matrix(emb, load_reference_candidate_ids(
        repo / "data/youtube_music/references/v2/reference_pools.json"))
    out = {}
    for ex in inputs:
        vec, _ = mean_seed_vector(ex.seed_video_ids, emb)
        ranked = [] if vec is None else rank_candidates(
            candidate_ids=ids, candidate_vectors=mat, query=vec, seed_vector=vec,
            excluded_ids=ex.seed_video_ids, top_k=5, retrieve_k=len(ids), rerank_seed_weight=0.0)
        out[ex.example_id] = (ex.seed_video_ids, [r.video_id for r in ranked])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("."))
    args = ap.parse_args()
    data = data_path()
    lists = old_ranked_lists(args.repo, data)
    truth = load_dataset_ground_truth(args.repo / "data/youtube_music/partial_examples/v3/dataset.json")
    store = load_catalog("pool")
    per, old_per, by_size = {}, {}, {5: [], 20: []}
    for eid, (seeds, ranked) in lists.items():
        gt = truth[str(eid).lower().replace("example-", "").lstrip("0") or "1"]
        ex = Example(f"ytm:{eid}", "ytm-test", None, (), tuple(f"yt:{s}" for s in seeds),
                     frozenset(f"yt:{v}" for v in gt["video_ids"]), {})
        rows = [store.row_of[f"yt:{v}"] for v in ranked]
        per[eid] = score_example(rows, store, ex)
        old = calculate_all_metrics(ranked + ["__pad__"] * (5 - len(ranked)), gt["video_ids"], k=[1, 5])
        old_per[eid] = old
        by_size[gt["seed_count"]].append(eid)
        for m in STORED:   # exact per-example agreement with the old evaluator
            assert abs(per[eid][m] - old[m]) < 1e-9, (eid, m, per[eid][m], old[m])
    rows_out, ok = [], True
    for m, stored in STORED.items():
        mine = (np.mean([per[e][m] for e in by_size[5]]), np.mean([per[e][m] for e in by_size[20]]),
                np.mean([per[e][m] for e in per]))
        for label, s, n in zip(("5 seeds", "20 seeds", "overall"), stored, mine):
            match = round(float(n), 4) == s
            ok &= match
            rows_out.append((m, label, s, round(float(n), 4), match))
    print(f"{'metric':<12} {'subset':<9} {'stored':>8} {'new':>8}  match")
    for m, label, s, n, match in rows_out:
        print(f"{m:<12} {label:<9} {s:>8.4f} {n:>8.4f}  {match}")
    print("PARITY", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
