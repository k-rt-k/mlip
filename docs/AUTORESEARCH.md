# Autoresearch harness

Reproducible, one-command evaluation of music-recommendation methods so teammates and agents can
compare ideas on one fixed scorer. Current numbers live only in
[`results/autoresearch/leaderboard.md`](../results/autoresearch/leaderboard.md); this file is protocol.

## Data layout
- Large artifacts live outside Git under `$MLIP_DATA` (default `~/mlip-data`): `mpd/`, `serving/`,
  `ytm-eval/`, `splits/v1/`, `eras/`, `cache/`, `autoresearch/runs/<run_id>/`,
  `autoresearch/leaderboard.jsonl` and `autoresearch/test_touches.jsonl`.
- `MANIFEST.json` lists every data file (bytes, sha256) except `autoresearch/` and `previews/`, so it
  covers `splits/`, `eras/` and `cache/`. Regenerate with `uv run python scripts/babel/manifest.py
  ~/mlip-data`; its hash is recorded per run, so regenerating it makes older runs non-rerunnable.
- Git holds code, configs (`experiments/autoresearch/configs/*.yaml`) and the generated leaderboard summary.

## Splits and hashes
- `splits/v1/{mpd-dev,mpd-test,ytm-test}.jsonl`, `exclude_pids.json` (mpd-dev + mpd-test pids) and
  `mpd-sub.json`; `SPLITS.json` records their sha256s and construction.
- `mpd-dev` is the iteration split. `mpd-test` and `ytm-test` are held out (see test-touch policy).
- `provenance.json` records the git sha and dirty flag, config hash, `uv.lock` hash, `env_hash`
  (sha256 of the sorted installed `name==version` list), data MANIFEST hash, torch/CUDA/driver
  versions and seed. `metrics.json` and the leaderboard row record `split_hash` (split file sha256),
  `catalog_hash` and `dirty`. Runs refuse a dirty tree (untracked, non-ignored files count), so
  commit the method before running.

## What a method may see
A method receives only its mode's inputs, via `evaluation.examples.mask_inputs`:
- `prompt`: text request only (seed songs removed).
- `seeds`: seed songs only (prompt removed).
- `both`: prompt and seeds.
Hidden songs and answer labels in `meta` are always stripped; the scorer keeps the original example and
drops seed keys before taking the top 50, so methods return `k_out + n_seeds` rows.
`ctx.seed_vectors` uses direct YTM CLAP vectors only for the current run's seed video ids.

Method protocol:
- `evaluate` calls the method once per `meta["n_seeds"]` slice (examples without `n_seeds` form their
  own slice), so the 5- and 20-seed examples of one playlist never share a call (asserted; a slice with
  two examples of one group raises). Example ids are opaque and deterministic, and each slice is ordered by
  opaque id; `pid` / `source_example_id` are not in `meta`. Each slice gets its own `ctx`, whose
  `allowed_video_ids` and direct seed vectors cover only that slice's seeds. Outputs are mapped back to
  the originals for scoring.
- Methods must be per-example pure: no information may flow between the examples of one call (no
  transductive pooling of other examples' seeds, no cross-example statistics). Methods keep no
  input-derived state across calls (no caching keyed by example content on `ctx` or in module globals);
  caches of catalog-derived data and models are fine.
- GPU-using experiments wrap their GPU work in `autoresearch.gpu_lock.gpu_slot("train" | "infer")`
  (capacity 1 train + 2 infer; waits, `timeout=` raises `TimeoutError`).

On MPD the "prompt" is the playlist title and the answers are the rest of that playlist, so MPD
prompt mode is title-conditioned continuation, not a free-text request like the YTM prompts.

Filesystem rules (methods and training code):
- Never read `autoresearch/` run directories or the leaderboard (they publish split hashes).
- Never read `splits/`, `ytm-eval/`, `exclude_pids.json`, `mpd-sub.json` or the leaderboard files.
- Training code MUST read MPD playlists through `evaluation.mpd_playlists.iter_train_playlists`,
  never raw `iter_playlists`. It verifies `exclude_pids.json` against `SPLITS.json` and drops every
  mpd-dev/mpd-test playlist.
- Popularity comes from `store.occurrences`, counted over training playlists only
  (`cache/occurrences-train.npy`, stamped with the exclude-list, archive and id-list sha256s). Never use
  `mpd/catalog.sqlite` occurrences: they include held-out playlists.

## Shared training data
`evaluation.train_matrix.load_train_matrix(store.ids)` returns the binary training-playlist x track
matrix (`X` CSR float32, plus row-aligned `titles`, `pids`, `modified_at`; `item_users()` gives `X.T`).
It reads only `iter_train_playlists` (dev/test excluded) and caches `cache/train-matrix-<ids hash>.npz`,
stamped with the exclude-list, archive and id-list sha256s. Build it for the full catalog once; get the
sub catalog with `m.columns(rows)` (the sub rows' indices into full) instead of a second archive pass.

## Catalogs
- `full`: the 1.03M-track MPD catalog (final numbers). `catalog_hash` = sha256 of `serving/index/catalog.json`.
- `sub` (`mpd-sub`, 100k): the need-set (every seed/hidden song of mpd-dev, mpd-test and ytm-test
  examples that is in the catalog) plus distractors. Distractors are drawn per full-catalog popularity
  decile (train-only counts) in proportion to the need-set's decile mix, so popularity does not reveal
  need-set membership; a decile short of non-need rows gives all of them and its shortfall moves to
  the nearest deciles. `SPLITS.json` records both histograms and `max_abs_share_diff`. `sub` numbers
  are higher than `full` and not comparable with it. `catalog_hash` = sha256 of `mpd-sub.json`.
- `pool` (YTM clip pool) is for the parity check only; `evaluation.run` refuses it.
- `full+pool`: full plus the YTM clip-pool rows, keyed by the ytm-test keyer (`evaluation.pool_keys`), whose
  recording key is not in full (`occurrences` 0); keying reads YTM track metadata. `catalog_hash` = sha256 over
  catalog.json, the pool npz files and the key inputs (deezer_map, lookup db, YTM dataset, references). Allowed in `evaluation.run`.

## Metrics
- Primary: `precision@5`, with `hit_rate@5`, `ndcg@5` and `recall@50` alongside.
- Guardrails: `pop_median@5`, `pop_p10@5`, `obscure_share@5`, `artist_unique@5`.
- Every metric carries a 95% bootstrap CI (resampled over playlists, 1000 draws) reported as
  `mean [lo, hi]`, overall and per seed-count group (`n_seeds=N`).
- The scorer (`evaluation/scoring.py`) is fixed; changing it requires re-baselining every row.

## Compare two runs and the merge rule
`uv run --group gpu python -m experiments.autoresearch.compare <run_a> <run_b>` (a = current best,
b = candidate) prints paired deltas b - a with 95% paired group-bootstrap CIs for P@5, Hit@5, NDCG@5
and R@50, overall and per `n_seeds`. It refuses runs that differ in split, catalog, mode,
`split_hash` or `catalog_hash`, or that are dirty. Merge rule (the code is the same rule):
- MERGE iff the overall 95% CI lower bound of delta `precision@5` (b - a) is > 0, and
- b's overall `pop_median@5` is at most 20% below a's: `(b - a) / a >= -0.20` (no check when a <= 0).
It prints MERGE or NO-MERGE with reasons (exit 0 / 1).

## Dependency freeze
Experiments must not change dependencies (`pyproject.toml`, `uv.lock`, or packages installed by hand).
Dependency changes go through the orchestrator on `ar/main`. `rerun` refuses when the `uv.lock` at
the recorded sha differs from the current one, or when `env_hash` differs from the current environment.

## Test-touch policy
`ytm-test` and `mpd-test` (matched by resolved path or file hash, so aliases and copies count) need
`--test`. Each touch is appended to `autoresearch/test_touches.jsonl` before the method runs (a crash
still counts), and the row carries `test_touch: true`; the leaderboard shows the running count. Use it
sparingly, for final candidates only. Rerunning a test-touch run is a new touch and needs `--allow-test-rerun`.

## Re-embedding rule
Re-embedding is allowed on `mpd-sub` only. The full 1.03M re-embed is a final step, done once and only
after the user approves it.

## Add a method and run it
1. Write `def my_method(examples, store, cfg, ctx) -> {example_id: [row, ...]}` in
   `experiments/autoresearch/methods/` (see `baselines.py`; `ctx` has the exact-search index, text
   encoder and `ctx.rng` for stochastic methods).
2. Add `experiments/autoresearch/configs/<name>.yaml` with `name, method ("module:function"), split, mode,
   catalog, seed` plus method options. `sampling_seeds: N` (default 1) runs the method N times with
   seeds `seed + i` (random, numpy, torch and `ctx.rng` reseeded) and averages per example.
3. Commit, then run (GPU box; CPU falls back to numpy exact search):
   `uv run --group gpu python -m evaluation.run --config experiments/autoresearch/configs/<name>.yaml`
   Add `--test` for a held-out split. Output goes to `autoresearch/runs/<run_id>/` (`config.json`,
   `provenance.json`, `predictions.json`, `per_example.json`, `metrics.json`, `log.txt`) and one
   leaderboard row is appended. Run ids are `date-time-micros-confighash-sha-random`, so parallel workers
   never collide.

## Rerun a run
`uv run --group gpu python -m experiments.autoresearch.rerun <run_id> [--keep] [--allow-test-rerun]`
- Refuses dirty runs, and runs whose `uv.lock` (recorded hash and the lock at the recorded sha),
  `env_hash`, data MANIFEST, split file or catalog file differ from the recording.
- Checks out the recorded sha in a temporary detached worktree, re-executes the config (row named
  `rerun:<name>`) and compares `metrics.json`: exact match for CPU runs, |delta| <= 1e-6 when
  provenance shows CUDA. Exit code 1 on mismatch.

## Regenerate the leaderboard summary
`uv run --group gpu python -m experiments.autoresearch.leaderboard_md` writes
`results/autoresearch/leaderboard.md`: best row per mode, split and catalog by `precision@5`, among
clean rows whose `split_hash` and `catalog_hash` match the current files. Reruns, dirty rows and
stale rows are excluded; the page shows the dirty and stale counts and the test-touch count
(distinct run ids in `test_touches.jsonl` or test-touch rows). Commit the result.

## Worktrees
The harness lives in git worktrees under `~/code/mlip-wt/`. A new worktree has no `data/youtube_music`;
link that directory only, never the whole `data/` (it also holds tracked LLM outputs):
`ln -s ~/code/mlip/data/youtube_music data/youtube_music` (git-ignored). `rerun` does this, and links
`.venv`, in its temporary worktree automatically.
