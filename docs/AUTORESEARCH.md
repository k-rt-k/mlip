# Autoresearch harness

Reproducible, one-command evaluation of music-recommendation methods so teammates and agents can
compare ideas on one fixed scorer. Current numbers live only in
[`results/autoresearch/leaderboard.md`](../results/autoresearch/leaderboard.md); this file is protocol.

## Data layout
- Large artifacts live outside Git under `$MLIP_DATA` (default `~/mlip-data`): `mpd/`, `splits/v1/`,
  `cache/`, `autoresearch/runs/<run_id>/` and `autoresearch/leaderboard.jsonl`.
- `~/mlip-data/MANIFEST.json` lists every data file with bytes and sha256; its hash is recorded in each run.
- Git holds code, configs (`experiments/autoresearch/configs/*.yaml`) and the generated leaderboard summary.

## Splits and hashes
- `splits/v1/{mpd-dev,mpd-test,ytm-test}.jsonl`; `SPLITS.json` documents their construction.
- `mpd-dev` is the iteration split. `mpd-test` and `ytm-test` are held out (see test-touch policy).
- Each run records the split file's sha256 (`split_hash`), `uv.lock` hash, data MANIFEST hash, git sha,
  torch/CUDA/driver versions and seed in `provenance.json`. Runs refuse a dirty tree (untracked,
  non-ignored files count), so commit the method before running.

## Modes
A method sees only its mode's inputs, via `evaluation.examples.mask_inputs`; it never sees hidden answers.
- `prompt`: text request only (seed songs removed).
- `seeds`: seed songs only (prompt removed).
- `both`: prompt and seeds.
Hidden songs and answer labels in `meta` are always stripped; the scorer keeps the original example and
drops seed keys before taking the top 50, so methods return `k_out + n_seeds` rows.

## Catalogs
- `full`: the 1.03M-track MPD catalog (final numbers).
- `sub` (`mpd-sub`): the need-set (every hidden/seed song the split's examples need) plus uniform random
  distractors, 100k tracks in total. Cheap for iteration. The need-set is popularity-skewed relative to a
  uniform sample, so `sub` numbers are inflated and not comparable with `full`; that skew is inherent.

## Metrics
- Primary: `precision@5`, with `hit_rate@5`, `ndcg@5` and `recall@50` alongside.
- Guardrails: `pop_median@5`, `pop_p10@5`, `obscure_share@5`, `artist_unique@5`.
- Every metric carries a 95% bootstrap CI (resampled over playlists, 1000 draws) reported as
  `mean [lo, hi]`, overall and per seed-count group (`n_seeds=N`).
- The scorer (`evaluation/scoring.py`) is fixed; changing it requires re-baselining every row.

## Merge rule
A change is merged only if the paired-bootstrap lower bound of the primary-metric improvement over the
current best is > 0, and no guardrail regresses beyond `pop_median@5` -20%.

## Test-touch policy
`ytm-test` and `mpd-test` (matched by resolved path or file hash, so aliases and copies count) need `--test`; every such run is logged with `test_touch: true`, and
the leaderboard shows the running count. Use it sparingly, for final candidates only. Rerunning a
test-touch run is a new touch and needs `--allow-test-rerun`.

## Re-embedding rule
Re-embedding is allowed on `mpd-sub` only. The full 1.03M re-embed is a final step, done once and only
after the user approves it.

## Add a method and run it
1. Write `def my_method(examples, store, cfg, ctx) -> {example_id: [row, ...]}` in
   `experiments/autoresearch/methods/` (see `baselines.py`; `ctx` has the exact-search index, text
   encoder and `ctx.rng` for stochastic methods).
2. Add `experiments/autoresearch/configs/<name>.yaml` with `name, method ("module:function"), split, mode,
   catalog, seed` plus method options (`stochastic: true` averages over `--sampling-seeds`).
3. Commit, then run (GPU box; CPU falls back to numpy exact search):
   `uv run --group gpu python -m evaluation.run --config experiments/autoresearch/configs/<name>.yaml`
   Add `--test` for a held-out split. Output goes to `autoresearch/runs/<run_id>/` (`config.json`,
   `provenance.json`, `predictions.json`, `per_example.json`, `metrics.json`, `log.txt`) and one
   leaderboard row is appended. Run ids are `date-time-micros-confighash-sha-random`, so parallel workers
   never collide.

## Rerun a run
`uv run --group gpu python -m experiments.autoresearch.rerun <run_id> [--keep] [--allow-test-rerun]`
- Checks out the recorded sha in a temporary detached worktree and fails loudly if `uv.lock`, the data
  MANIFEST or the split file hash differs from the recording.
- Re-executes the config (its leaderboard row is named `rerun:<name>`) and compares `metrics.json`:
  exact match for CPU runs, |delta| <= 1e-6 when provenance shows CUDA. Exit code 1 on mismatch.

## Regenerate the leaderboard summary
`uv run --group gpu python -m experiments.autoresearch.leaderboard_md` writes
`results/autoresearch/leaderboard.md` (best row per mode, split and catalog by `precision@5`, reruns
excluded, test-touch count). Commit the result.

## Worktrees
The harness lives in git worktrees under `~/code/mlip-wt/`. A new worktree has no `data/youtube_music`;
link that directory only, never the whole `data/` (it also holds tracked LLM outputs):
`ln -s ~/code/mlip/data/youtube_music data/youtube_music` (git-ignored). `rerun` does this, and links
`.venv`, in its temporary worktree automatically.
