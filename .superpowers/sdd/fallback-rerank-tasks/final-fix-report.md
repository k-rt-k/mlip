# Final fix wave report

- I1: leaderboard.md restored to 9f9fb2e (not regenerated). leaderboard_md.render warns when catalog_hash is None for a catalog with rows. Test: test_warns_when_catalog_hash_unavailable_for_catalog_with_rows.
- I2: STATUS Implication rewritten (sparse candidates ~9%/~8 per request, oracle reorder P@5 ~0.5, gap is ranking signal); the "caps any reranker" sentence removed.
- M1: STATUS wording "Main regularised variant -0.004 [-0.012, +0.005]; ablations -0.002 to -0.004, none significant."
- M2: title-familiarity softened, with the 9,701 vs 15,318 distinct-titles note.
- M3: compare.main with --title-buckets checks file_hash(split path) == metrics.split_hash, else Incomparable. Test: test_cli_title_buckets_refuses_changed_split_before_header.
- M4: slice_runs recomputes metrics.aggregate via evaluation.scoring.aggregate(group_key="group") (n_boot passed from CLI); empty slice keeps pop None. Tests updated (precision@5 recomputed, n_seeds entries present).
- M5: check_comparable runs before slicing/printing the header. Test: test_cli_incomparable_pair_prints_no_slice_header.
- M7: fb-learned-v1.yaml comment updated (config_hash hashes the parsed cfg dict, so comments do not affect it). Unused `store` param removed from fallback_features.candidates; callers and tests updated.
- M8 (partial): eligible_rows returns int64 and raises ValueError when empty. Test: test_eligible_rows_int64_and_empty_raises. No files moved.
Suite: 679 passed, 1 skipped.
