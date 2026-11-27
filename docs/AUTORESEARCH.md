# Autoresearch harness

Reproducible, one-command evaluation of music-recommendation methods so teammates and agents can
compare ideas on one fixed scorer. Current numbers live only in
[`results/autoresearch/leaderboard.md`](../results/autoresearch/leaderboard.md); this file is protocol.

## Data layout
- Large artifacts live outside Git under `$MLIP_DATA` (default `~/mlip-data`): `mpd/`, `serving/`,
  `ytm-eval/`, `splits/v1/`, `eras/`, `cache/`, `autoresearch/runs/<run_id>/`,
  `autoresearch/leaderboard.jsonl`, `autoresearch/test_touches.jsonl`, `autoresearch/checkpoints/`
  (trained models), `autoresearch/gpu/` (GPU slot lock files) and `temporal/` (temporal-study caches and logs).
- `MANIFEST.json` lists data files (bytes, sha256) except `autoresearch/`, `previews/`, `cache/` (cache
  files carry their own sha256 stamps), `reports/`, `temporal/`, `gpu/` and `*.log`. Regenerate with
  `uv run python scripts/babel/manifest.py ~/mlip-data`; its hash is recorded per run, so regenerating it
  makes older runs non-rerunnable.
- Git holds code, configs (`experiments/autoresearch/configs/*.yaml`) and the generated leaderboard summary.

## Splits and hashes
- `splits/v1/{mpd-dev,mpd-test,ytm-test}.jsonl`, `exclude_pids.json` (mpd-dev + mpd-test pids) and
  `mpd-sub.json`; `SPLITS.json` records their sha256s and construction.
- `mpd-dev` is the iteration split. `mpd-test` and `ytm-test` are held out (see test-touch policy).
- `provenance.json` records the git sha and dirty flag, config hash, `uv.lock` hash, `env_hash`
  (sha256 of the sorted installed `name==version` list), data MANIFEST hash, `checkpoint_hashes`
  (sha256 of every file in each `checkpoint:` dir the config names, at any depth), torch version, torch's
  build CUDA version (`cuda`), whether a GPU was usable (`cuda_available`), driver version and seed. `metrics.json` and the leaderboard row record `split_hash` (split file sha256),
  `catalog_hash` and `dirty`. Runs refuse a dirty tree (untracked, non-ignored files count), so
  commit the method before running.

## What a method may see
A method receives only its mode's inputs, via `evaluation.examples.mask_inputs`:
- `prompt`: text request only (seed songs removed).
- `seeds`: seed songs only (prompt removed).
- `both`: prompt and seeds.
Hidden songs and answer labels in `meta` are always stripped; the scorer keeps the original example and
drops seed keys before taking the top 50, so methods return `k_out + n_seeds` rows.
`ctx.seed_vectors` uses direct YTM CLAP vectors only for the current slice's seed video ids.
`split` is blanked in the masked copy, so a method cannot tell held-out splits apart.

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
- GPU slots: `autoresearch.gpu_lock.gpu_slot("train" | "infer")` (capacity 1 train + 2 infer, flock
  files under `autoresearch/gpu/`; waits, `timeout=` raises `TimeoutError`). Trainers (`train_*`) and the
  temporal study take a slot. `evaluation.run` does not: its exact search and CLAP text encoder use the GPU
  unthrottled, so do not start more parallel runs than the GPU can hold.

On MPD the "prompt" is the playlist title and the answers are the rest of that playlist, so MPD
prompt mode is title-conditioned continuation, not a free-text request like the YTM prompts.

Filesystem rules (methods and training code):
- Never read `autoresearch/` run directories or the leaderboard (they publish split hashes). Methods may
  read only `autoresearch/checkpoints/` there (see Checkpoints).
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

## Checkpoints
- Trainers (`experiments/autoresearch/train_adapter.py`, `train_ltr.py`) write
  `autoresearch/checkpoints/<kind>-<config hash>/` once: into a temp dir, then renamed; an existing
  directory is refused, so retrain under a new config. Methods load it via the config key `checkpoint`
  (also nested, e.g. `fallback_opts.checkpoint`).
- `meta.json` holds the config, git sha and the train-matrix stamp (exclude-list, archive and id-list
  sha256s, plus `n_ids`). Loading refuses unless the catalog's ids START WITH the checkpoint's id list
  (so `full+pool`, which appends pool rows to `full`, is accepted) and that prefix's current cache stamp
  matches; adapters also check the CLAP revision.
- Each run records `checkpoint_hashes` and `rerun` refuses if any checkpoint file changed. A run that
  predates this field is rerun with a WARNING and its result line is marked `unverified-checkpoint`.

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
  catalog.json, the pool npz files and the key inputs (deezer_map, lookup db, YTM dataset, references). Allowed
  in `evaluation.run`; because keying reads ytm-test metadata, a run on any other split logs a test touch too.
  **Answer-enriched:** the pool holds only YTM eval songs (seeds, hidden songs, references), so nearly every
  added row is some example's answer. Results on `full+pool` are an UPPER BOUND on what adding missing songs
  recovers, not a realistic catalog expansion. Pool rows are distinguishable (`yt:` ids, popularity 0, empty
  artist), and the high hit rate of unlabelled pool songs in the temporal study is likely this artifact.
  Methods must not condition on `yt:` ids, `occurrences == 0` or an empty artist.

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

## Title buckets and the simulated fallback
`experiments/autoresearch/title_buckets.py`: `bucket(title) = int(sha256(normalize(title))[:8], 16) % 10`.
H = buckets {0,1} (evaluation titles), R = {2,3} (reranker-training titles), A = {4..9}
(adapter-training titles). It is a pure function of the text, so trainers need no split access.
- `train_adapter --exclude-buckets 0,1,2,3` trains an adapter that never saw H or R titles.
- `train_fallback_rerank --adapter <ckpt> --buckets 2,3` refuses an adapter that saw the training
  buckets unless `--allow-adapter-overlap`; validation is split by normalised title; `--per-title-cap`
  limits repeated titles.
- Fallback methods run in prompt mode on all of mpd-dev; judge them with
  `compare <a> <b> --title-buckets 0,1` (paired bootstrap and merge rule on that slice; the
  popularity guard also uses the slice).
- Prompt-only features are identical for every playlist sharing a title, so validation must be split
  by title; playlist splits reward title memorisation.

## Title-out evaluation of the title path
MPD-dev prompts are playlist titles that mostly recur in training, so exact title lookup is handed the
answer. Stack option `title_exclude_buckets: [0, 1]` removes every train title in those buckets from
the title index and routing (exact, TF-IDF, semantic); their playlists stay in the co-occurrence matrix.
Score on the H slice with `compare <a> <b> --title-buckets 0,1`. `title_dup_sim: 0.8` also drops, per
request, index titles with TF-IDF cosine >= 0.8 (near-copies) and disables exact lookup for every
request, so it changes all of dev, not only H. Title-out runs refuse an adapter (fallback or
`title.adapter_checkpoint`) whose `exclude_buckets` do not cover the excluded buckets, and log a
`title-out {...}` line with `reachable_excluded` (must be 0). Free-text behaviour, which MPD titles
cannot measure, is checked with `python -m experiments.autoresearch.prompt_adherence` (descriptive
and synthetic prompts; CLAP-based genre agreement is a guardrail only).

## Free-text dev split
`mpd-dev-freetext` (`$MLIP_DATA/splits/v1/`): MPD-dev examples whose title prompt is rewritten by a
local LLM (`local-llm start gemma`, temperature 0, thinking off) into the request a listener might
type; hidden songs and seeds are unchanged and the LLM sees only the title. Titles without musical
intent are dropped (1,365 of 1,529 titles kept; 3,656 of 4,000 examples). Built by
`python -m experiments.autoresearch.freetext` from cached rewrites (`$MLIP_DATA/freetext/`), so it
rebuilds byte-identically without the LLM. `meta.title` keeps the source title, so
`compare --title-buckets` and title-out (`title_exclude_buckets`) work on it. Rewrites carry one
intent each (derived from short titles); multi-aspect requests are checked with `prompt_adherence`.

## Multi-aspect dev split
`mpd-dev-multi`: two MPD-dev playlists merged into one example. The local LLM sees only the two titles
and writes one request for songs fitting both; ground truth is the union of both playlists' hidden songs
(`meta.parts` keeps each side) and seeds are concatenated. Titles must be kept by the free-text rewrite,
differ after normalisation and share no word; each playlist is used once; both titles are in title
buckets 0,1 or both outside, so `compare --title-buckets 0,1` (all titles of an example must be in the
buckets) with `title_exclude_buckets: [0, 1]` gives the title-out slice (177 pairs). 913 pairs, 1,826
examples; built by `python -m experiments.autoresearch.multiaspect` from cached rewrites. Report
`multiaspect --coverage RUN_ID` (share of examples whose top-k hits both playlists) next to P@5: a method
serving one aspect still scores on the union.

## Dependency freeze
Experiments must not change dependencies (`pyproject.toml`, `uv.lock`, or packages installed by hand).
Dependency changes go through the orchestrator on `ar/main`. `rerun` refuses when the `uv.lock` at
the recorded sha differs from the current one, or when `env_hash` differs from the current environment.
Shared `evaluation/` modules import scipy, pandas and pyarrow, which are in the `gpu` dependency group:
install with `uv sync --group gpu`.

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
  `env_hash`, data MANIFEST, split file, catalog file or checkpoint files differ from the recording.
  The MANIFEST check compares the stored `MANIFEST.json` file, which is not recomputed: edits under
  `eras/` or `ytm-eval/` go unnoticed until it is regenerated. `catalog_hash("full")` covers
  `catalog.json`, not the `index.faiss` vectors or occurrences.
- Checks out the recorded sha in a temporary detached worktree, re-executes the config (row named
  `rerun:<name>`) and compares `metrics.json`: exact match for CPU runs, |delta| <= 1e-6 when the
  run had a usable GPU (`cuda_available`; older runs: torch's build CUDA version). Exit code 1 on mismatch.

## Regenerate the leaderboard summary
`uv run --group gpu python -m experiments.autoresearch.leaderboard_md` writes
`results/autoresearch/leaderboard.md` from clean rows whose `split_hash` and `catalog_hash` match the
current files: the best row per mode, split and catalog by `precision@5` on development splits only, and
a "Final held-out evaluation" table listing every `final-*` config on `mpd-test` / `ytm-test` once (its
latest row, no best selection). `full+pool` rows are marked answer-enriched. Reruns, dirty rows and
stale rows are excluded; the page shows the dirty and stale counts and the test-touch count
(distinct run ids in `test_touches.jsonl` or test-touch rows). Commit the result.

## Temporal study outputs
`python -m experiments.temporal.run_all` writes `results/temporal/{name}.json|md`, `figures/` and
`summary.md` (committed). Large intermediates (rank and harness caches, dev `modified_at`, intervention
run ids, logs) go to `$MLIP_DATA/temporal/`, which MANIFEST skips. One invocation logs one ytm-test
touch, plus the harness touches of the intervention runs unless `--reuse-runs` re-analyses them.

## Worktrees
The harness lives in git worktrees under `~/code/mlip-wt/`. A new worktree has no `data/youtube_music`;
link that directory only, never the whole `data/` (it also holds tracked LLM outputs):
`ln -s ~/code/mlip/data/youtube_music data/youtube_music` (git-ignored). `rerun` does this, and links
`.venv`, in its temporary worktree automatically.
