# MLIP Course Project (CMU 10-718: Machine Learning In Practice)

## Project and Current State

Four-person team building a natural-language-guided music playlist recommender.
Input: a text request and optionally songs already in a playlist. Output: ranked
song suggestions that the user can accept or refine through further requests.
The current scope does not use personal listening history for recommendations.
The first baseline milestone covers prompt-only generation and partial-playlist
continuation using public **YouTube Music** playlists (reference dataset v2
assembled for twenty prompts).
The LLM also takes prompt + partial inputs (live in Playlist Lab; not scored offline).

As of **2026-12-05** the **current stage is the final project: a temporal
distribution shift study** (topic submitted 2026-11-20; amendment in
`docs/SCOPE.md`, answers in `milestones/final_project_topic.md`). It slices the
deployed retrieval arm, CLAP over the Spotify MPD catalog (playlists Jan 2010 to
Nov 2017), by song release era to test whether quality drops for newer music
and newer word usage, and whether losses come from missing catalog songs or
weaker CLAP matches. Era labels, per-era analyses (also for the improved CLAP arm
`clap_plus`), the word-usage test, drift analyses and a post-2017 YouTube Music test
set with ground truth (Q7) are done (`results/temporal/`);
the report is Overleaf `temporal_shift.tex` (final compile and rubric review
open). An autoresearch loop
(`docs/AUTORESEARCH.md`) replaced CLAP-only ranking offline with MPD
co-occurrence + title matching + CLAP fallbacks (`methods/stack.py`).

The field evaluation milestone (due 2026-11-19) deployed Playlist Lab on public
AWS HTTPS (`evaluation_app/`, `deploy/aws/`, `docs/AWS_OPERATIONS.md`); the
design is set at deploy time. The first pilot (paired, retrieval vs one
baseline, 41 sessions) is analyzed and written up (`field_evaluation.tex`). The
second pilot (branch `feat/clap-plus`) runs 2026-12-03 to 12-08: single screen,
each round drawn from `clap_plus`, `llm` and `playlist_search`; its analysis is
open. A `stack` arm uses the same bundle mechanism but is not deployed.
Earlier milestones scored co-occurrence, YouTube Music continuation, Radio Pool,
playlist search, zero-shot LLM, prompt-only FAISS retrieval, seed-only CLAP, and
prompt + playlist fusion on 20 prompts and 40 partial inputs (precision@5 and
hit rate@5 primary, NDCG@5 also reported); those milestones are submitted.

Durable data facts: twenty prompts have three cached reference playlists each
(60 playlists, 4,475 video IDs); twenty source playlists have paired five- and
twenty-song seed-only private copies (40 inputs) owned by `mlip.team0@gmail.com`,
with hidden songs saved separately. The current partial dataset is
`data/youtube_music/partial_examples/v3/` (v2 kept for compatibility).
Credential-free dataset and Radio Pool ZIPs with checksum manifests are in
`datasets/`; extract from the repository root as described in `README.md`.
Browser headers are the only supported account-auth method. CLAP embeddings for
2,391 eval songs and ~1.03M MPD tracks live on Babel storage, not Git.
Read `docs/STATUS.md` for the latest results, remaining evaluation work, and open issues.

## Read Before Working

1. `docs/SCOPE.md` — original submitted proposal, preserved verbatim, plus
   separately recorded durable scope amendments. Stable reference for project
   intent; never use it to track implementation progress.
2. `docs/STATUS.md` — concise present state, deliverables, ownership, and remaining
   milestone work. Completed-task summaries appear newest first.

Keep this file short. Put detailed plans and results in the linked documents.
Explicit user instructions take precedence; reconcile affected docs when the
team changes direction. Do not treat historical docs as current requirements.

## Repo Layout

- `spotify/` — music API/authentication and feasibility tooling, MPD catalog,
  Deezer matching, and CLAP preview-embedding pipelines (Babel sbatch scripts)
- `llm/` — zero-shot generation, catalog resolution, and tests
- `evaluation/` — partial-playlist metrics, recording-identity metrics, and evaluation runners
- `retrieval/` — shared CPU FAISS search, catalog preparation, persistence, and ANN benchmarks
- `autoresearch/` — autoresearch harness core (run provenance, leaderboard, CLAP text cache); runner/splits/scorer in `evaluation/`, configs/methods/compare/rerun in `experiments/autoresearch/`; protocol in `docs/AUTORESEARCH.md`
- `experiments/temporal/` — temporal-shift analyses; `python -m experiments.temporal.run_all` writes `results/temporal/`
- `experiments/retrieval/` — run-specific prompt-retrieval diagnostics; ongoing learned-model code remains in the feature worktree
- `evaluation_app/` — Playlist Lab paired-study web app and participant results analysis
- `deploy/aws/` — EC2/CloudFront deployment for the app; operations in `docs/AWS_OPERATIONS.md` and `scripts/operations/`
- `baselines/` — co-occurrence and Radio Pool baselines, candidate collection, and runners
- `predictions/` — saved co-occurrence, YouTube Music, Radio Pool, and LLM predictions for all 40 inputs (plus LLM prompt-only)
- `youtube_music/` — public playlist collection, seed-only copies, suggestions,
  browser-auth setup, and tests; script docstrings contain usage
- `youtube_music/scripts/setup_auth.py` — paste Copy as fetch (Node.js) input from `mlip.team0@gmail.com` to refresh browser credentials and test authentication; usage is in the file.
- `prompts.txt` — twenty synthetic prompts explicitly requested by the user
- `datasets/` — approved, credential-free baseline and Radio Pool ZIPs with checksum manifests
- `data/` — extracted datasets/local artifacts (gitignored), plus explicitly committed LLM run outputs
- `docs/` — `SCOPE.md`, `STATUS.md`, and existing API/feasibility references
- `milestones/` — assignment deliverables, including `initial_ml_solution.md` and `baselines.md`.
- `scripts/git-hooks/` — secret guards; setup instructions in `README.md`
- `scripts/validation/` — one-off integrity audits of Babel embedding outputs
- `writeup/` — gitignored local clone of the Overleaf report (own repo; sync with `git -C writeup pull`/`push`)
- `w0_writeup.md` — initial Spotify project idea; current scope is in `docs/SCOPE.md`
- `CLAUDE.md` — existing symlink to this file, sharing the same agent guidance

## Code Conventions

- Keep exploratory model/ranking runners separate from shared `retrieval/` code.
  Keep large Babel artifacts and model caches on data storage; outputs stay gitignored.
- Flag missing credentials, access, inputs, or unfinished requirements immediately; stop dependent work and ask for what is needed rather than substitute assumptions or present incomplete work as ready.
- **Reuse first.** When writing experiments, use existing code functions. Before
  writing any new function, search the codebase for an existing implementation
  and call that instead.
- **Design for future callers.** If the code doesn't exist yet, reason about
  whether the snippet should be callable in this manner by future work, and
  shape its interface accordingly (vs. keeping it local to the experiment).
- **Modularity and maintainability are priorities** — prefer small, composable
  functions over monolithic scripts.
- **Inline documentation**: short and sweet. Brief docstrings/comments that say
  what and why, nothing verbose.
- **Tests-first applies to shared/library code**, not one-off experiment scripts.

## Shared Documentation

- Maintain just `docs/SCOPE.md` and `docs/STATUS.md` for project coordination.
  Keep task-specific usage and interface details in the relevant source files;
  do not create separate task READMEs or decision logs unless requested.
- Treat `STATUS.md` as a shared present-state board, not an implementation or
  single-session log. Consolidate a teammate's completed task into one concise, dated
  outcome summary: ready deliverables, owner, essential artifact pointers,
  material limitations/blockers, and remaining work. Update the milestone
  checklist to match; do not add entries for intermediate steps (e.g. 10 prompts
  followed by 10 more when the present result is 20).
- Assume teammates share/push updates when a task is complete. Publish one
  completed-task summary, not incremental entries for work within that task.
  Report the final supported setup (e.g. browser authentication), not discarded
  alternatives, failed attempts, debugging milestones, or historical decision
  explanations. Include an unresolved blocker only if it still affects current work.
- New teammates may prepend their own completed-task summaries.
  Revise or merge overlapping entries rather than repeat the same facts. Remove
  superseded or stale summaries as the board grows; preserving every historical
  entry is not a goal. Keep it information-dense and easy to scan. Commands,
  debugging history, and detailed results belong in source docstrings or artifacts.
- Write `STATUS.md` for all teammates, not as an agent memory log. Record project
  facts and ownership neutrally; exclude chat narration, personal agent reminders,
  and instructions restricting the current agent's task. Agent guidance belongs
  here, and usage details belong in source files.
- Keep the submitted proposal in `SCOPE.md` unchanged. Update only its separate
  amendments when the team intentionally changes goals, boundaries, data
  strategy, or evaluation approach (e.g. interim proxies before participant
  ratings). Never put stages, completion counts, test results, owners, blockers,
  or task checklists there. Those belong in `STATUS.md`; keep this overview
  current. Distinguish proposed plans from implementation and verified results.
- Share context through synchronized Git changes, following the user's
  commit/push instructions. Commit only explicitly approved dataset bundles;
  keep extracted data ignored. Never commit secrets, personal histories,
  identifiable feedback, or raw user prompts. The explicitly requested synthetic
  pilot prompts in `prompts.txt` are shared experiment inputs.

## Branch & Worktree Workflow

- **Small features**: commit directly to the current branch.
- **Large features** (multi-file / multi-session work that warrants an
  implementation plan): develop in a git worktree. When writing the
  implementation plan for a large feature, name the worktree in it.
- **When in doubt, ask.** Unless the branch-vs-worktree call is totally obvious,
  ask the user before deciding.
