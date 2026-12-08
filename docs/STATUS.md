# Project Status

Scope: [SCOPE.md](SCOPE.md). Deliverables:
[final project topic](../milestones/final_project_topic.md),
[field evaluation design and model revision](../milestones/field_evaluation_design_and_model_revision.md),
[initial ML solution](../milestones/initial_ml_solution.md),
[baselines milestone](../milestones/baselines.md).

## 2026-12-07 — Ignored suggestions listed last, deployed mid second pilot (Kartik)

- **Deployed 2026-12-07 16:22 UTC** (branch `feat/demote-ignored`, `evaluation_app/*.py` only): songs
  offered earlier in a session and neither kept nor rejected now go behind every unseen candidate, for
  every arm (ranking services via `retrieval_service.catalog_tracks`, then the backend after YouTube
  resolution); rejected and playlist songs are still never offered again. Live check: all three arms
  returned 5 songs with no repeat of rejected or ignored songs, about 0.2-0.5 s slower.
- **Analysis:** rounds started before the deploy time (last one 06:11 UTC) used the old ordering; split
  or note it in the second-pilot analysis. First-round suggestions are unchanged. Pre-deploy database
  backup: `data/evaluation_app/live-exports/predeploy-demote-20261207T162110Z/` (gitignored);
  rollback source on EC2: `/opt/playlist-lab/source-backup.TQBO3Tz3/source.tar`.

## 2026-12-03 — Second pilot live: `clap_plus` vs LLM and playlist search, single screen (Kartik)

- **Live on public HTTPS from 2026-12-03 13:00 to 2026-12-08 23:59 EST** (branch
  `feat/clap-plus`; EC2 `playlist-lab-migration`). Setup `single`: each round's
  recommender is drawn independently with equal weights over `clap_plus`, `llm`
  and `playlist_search` (`MLIP_STUDY_ARM_WEIGHTS`, fixed per session), and the
  participant sees one suggestion list. An on-instance systemd timer stops the
  instance at the end of the window; termination protection is on. The 41-session
  first-pilot database was exported before the switch (see Remaining pilot work).
- **`clap_plus`** (`experiments/autoresearch/methods/clap_plus.py`) is improved
  CLAP only, no co-occurrence or title matching: seeds use the seed centroid,
  text uses the trained text adapter, text + seeds use `normalise(0.3 * adapter +
  0.7 * centroid)`, each followed by a popularity rerank; no usable signal returns
  the most popular songs. mpd-dev P@5: seeds .103 (plain centroid .010), blend
  .098 (w sweep 0.1-0.7: 0.1-0.3 tie, 0.5 .092, 0.7 .084); text is the stack's
  adapter fallback (held-out mpd-test .067). Served from a checksummed bundle;
  `evaluation_app.stack_parity` checks harness vs serving top-50 parity (199/200
  identical lists on EC2, one float near-tie).
- **Checks on EC2 before opening:** retrieval RSS 4.7 GB, encoder 0.8 GB, 9.7 GB
  free; per-request latency `clap_plus` 1.2-1.5 s, `playlist_search` 3.4-3.8 s,
  `llm` ~9 s (participants may notice the slower arm). Team YouTube Music
  credentials were refreshed on 2026-12-03 and pass the auth check.
- **Analysis (per-turn, intention to treat):** a round counts against its drawn
  arm even if it showed nothing (empty, unavailable or not-applicable = zero
  keeps); arms are compared within request mode, then averaged per participant.
  `playlist_search` does not handle text + playlist requests (not applicable,
  another arm fills the screen), so it scores zero in that mode by design; decide
  before unblinding whether to report that mode with or without it.
- **Limitation:** rounds share one playlist, so kept songs from earlier rounds
  shape later rounds of either arm; the final rating cannot be attributed to an arm.
- **Remaining:** export and analyze after 2026-12-08 (`evaluation_app.results`;
  steps in [AWS_OPERATIONS.md](AWS_OPERATIONS.md) section 8).

## 2026-11-22 — Autoresearch loop and temporal shift study (Kartik)

- **Harness (ready).** One-command, reproducible scoring on the full 1.03M-track
  MPD catalog: P@5 primary (Hit@5, NDCG@5, R@50), popularity guardrails,
  playlist-bootstrap CIs, provenance, rerun, paired compare and merge rule.
  Splits: `mpd-dev` (iteration), held-out `mpd-test` (primary) and `ytm-test`
  (40 YTM inputs + 20 prompts; catalog-gap study). Protocol:
  [AUTORESEARCH.md](AUTORESEARCH.md); numbers:
  [leaderboard](../results/autoresearch/leaderboard.md). Data in `~/mlip-data`.
- **Recommender (held-out mpd-test, P@5).** `experiments/autoresearch/methods/stack.py`
  combines MPD co-occurrence (RP3beta + playlist-kNN), training-title matching,
  a CLAP text adapter fallback and a CLAP bridge for seeds missing from MPD:
  seeds .249, text + seeds .250, text only .136, against the deployed CLAP arm's
  .009 (seed centroid), .0008 (fusion) and .0003 (text) and the popular-tracks
  floor .046. On `ytm-test` it scores .085 / .080 / .040 where every CLAP
  baseline scores 0. Recommendations are mainstream (median ~12k training
  playlists vs 8-25 for CLAP), addressing the "too obscure" feedback; randomised
  sampling only lowered P@5. Servable as the Playlist Lab `stack` arm (branch
  `feat/stack-arm`) but not deployed: the second pilot tests the CLAP-only
  `clap_plus` arm instead (entry above).
- **Temporal study.** [results/temporal/summary.md](../results/temporal/summary.md)
  (`python -m experiments.temporal.run_all`). Newer songs are missing from the
  catalog (post-2017 YTM hidden songs present 1/111 by ISRC era vs 155/251 for
  <=2009). Within 2009-17, CLAP shows no era decline (declines larger than 13%
  in odds ruled out); the co-occurrence ranker ranks 2014-17 songs lower at
  equal popularity (OR 0.55-0.76). Adding the YTM eval pool recovers little (an
  upper bound: the pool is answer-enriched). Post-2017 trend terms never appear
  in MPD titles, and CLAP matches them less strongly than old genre names.
- **Improved CLAP by era (2026-12-05, branch `ar/clap-plus-eras`).** `clap_plus`
  added to Q1b, Q2 and Q2b ([encoder_gap.md](../results/temporal/encoder_gap.md)).
  On mpd-dev its seeds path finds 10x more in-catalog hidden songs than the plain
  centroid (hit@50 .060 vs .006), and still shows no consistent in-window era
  effect (2014-17 vs <=2009 odds ratio ISRC 0.91 [0.84, 1.00], Deezer 1.38
  [1.16, 1.62]; flexible popularity control 1.02-1.58, direction not robust). Its
  text path (adapter) ranks 2014-17 songs lower at equal popularity in most fits
  (ISRC 0.64 [0.57, 0.74], Deezer 0.71 [0.59, 0.85]; flexible 0.70-0.82).
  `clap_plus` cannot answer the post-2017 question, for a structural reason
  (Q7 below answers it for plain CLAP): the popularity rerank scores songs by MPD training occurrences, which are 0 for every added
  pool or post-2017 song, so on ytm-test `clap_plus` never places an added song
  in its top 50 (0 of 5,000 slots, vs 167 of 2,000 for the plain centroid) and
  finds 0/196 ISRC post-2017 hidden songs (0/2,272 non-MPD songs on the Q7 test
  set). A popularity prior learned from the old catalog hides new music.
- **Drift (2026-12-02, branch `ar/post2017-corpus`).** Covariate drift (Q5,
  [embedding_drift.md](../results/temporal/embedding_drift.md)): with song source
  held fixed (LAION-DISCO by ISRC era, pre-2018 control sample), CLAP audio
  separates from 2014-17 gradually in both directions (probe AUC 2010-13 0.62,
  <=2009 0.75, 2018-20 0.66, 2021+ 0.73), and the nearest catalog song is as
  close for 2021+ songs (cos 0.920) as for 2014-17 (0.923): no jump, no coverage
  hole. Concept drift (Q6, [name_drift.md](../results/temporal/name_drift.md);
  22 mood/activity terms frozen in `experiments/temporal/mood_terms.yaml`): 20/22
  terms select different audio before 2017 than in 2017 (background-adjusted,
  beyond a same-size null), and CLAP text-audio alignment falls over 2013-17 for
  8 (dance, party, workout, ...), rises for chill, feels, throwback.
- **Limits.** MPD "prompts" are playlist titles (97.8% match a training title),
  so free-text quality rests on the 20 YTM prompts. ISRC and Deezer agree on era
  about 76% of the time; ~70% of YTM hidden songs have no era label.
- **Report.** Overleaf `temporal_shift.tex` (see Final project below).

## Final project: temporal distribution shift (topic submitted 2026-11-20)

Study of the deployed CLAP retrieval arm over the MPD catalog (playlists from
January 2010 to November 2017). [Submitted answers](../milestones/final_project_topic.md).
Analyses and report: Kartik. Report: Overleaf `temporal_shift.tex` (renamed from
`final_project.tex` on 2026-12-01; Q2b, Q5 and Q6 added 2026-12-02); presented
2026-12-02 (`sections/final_presentation.tex`); final report due one week later.

- [x] Label catalog and reference songs with release dates (ISRC year + Deezer
  dates; `~/mlip-data/eras`, 2026-11-22).
- [x] Score retrieval by release era, attribute losses to catalog vs encoder,
  and test word-usage shift ([results/temporal](../results/temporal/summary.md);
  `python -m experiments.temporal.run_all`, code in `experiments/temporal/`).
- [x] Post-2017 distractors (Q2b): 81,940 real post-2017 non-answer songs
  (LAION-DISCO sample, same Deezer-preview CLAP pipeline) added to `full+pool`
  change almost nothing (reachable hits 61 to 60 of 973), so the pool result is
  not an artefact of answer enrichment.
- [x] Audio-embedding drift (Q5): newer songs drift gradually in CLAP space at
  the same rate as older eras (same-source probe AUC vs 2014–17: 0.66 for
  2018–20, 0.73 for 2021+, 0.62 for 2010–13), and their nearest catalog song is
  as close as for older songs (cosine 0.920 vs 0.923). No evidence that CLAP
  places post-2017 audio worse; the measured loss is missing songs.
- [x] Mood-name concept drift (Q6): 20 of 22 frozen mood/activity terms select
  measurably different music in earlier years than in 2017, and CLAP text–audio
  alignment falls over 2013–17 for 8 of them (e.g. dance −40%, party, workout).
  Prompt retrieval should lean on current playlist titles or a retrained adapter.
- [x] Draft the report (`temporal_shift.tex`, figures in `figures/final_project/`).
- [x] Drift analyses: Q2b distractors, Q5 embedding drift, Q6 mood-name drift (report sections and figures added 2026-12-02).
- [x] Era analysis with improved CLAP (`clap_plus`, 2026-12-05): see the
  autoresearch entry above; report sections Q1b, Q2, Q2b and limitations updated.
- [x] `mpd-sub` record: no experiment re-embedded audio. All 8 `mpd-sub` runs are
  plain `seed_centroid`/`clap_text` baselines (harness checks); every method,
  including the text adapter, uses the frozen CLAP vectors. The report's claim
  that "no re-embedded encoder beat the frozen embeddings" was corrected.
- [ ] Compile and review the report in Overleaf: sections checked by hand (braces,
  references, figure files); no local LaTeX toolchain, and the final-report rubric
  is not in the repository.
- [x] Post-2017 test set with ground truth (Q7, 2026-12-05,
  [p17test.md](../results/temporal/p17test.md)). Design frozen before collection
  (`experiments/temporal/p17test.yaml`): 42 queries (20 trend terms, 22 mood
  terms + "2024") found 204 public YouTube Music playlists; all 10,377 tracks went
  through the Deezer strict match + pinned CLAP pipeline (3,809 embedded,
  `$MLIP_DATA/post2017/testset/`); 55 playlists have >= 20 embedded songs, mostly
  ISRC 2018+ (5 seeds, 2,521 hidden songs, catalog `full+post2017+p17test`).
  Among hidden songs outside MPD (one embedding pipeline, zero MPD popularity),
  plain CLAP finds post-2017 songs more often than older ones (hit@50 +0.040
  [+0.016, +0.064], ISRC era), through era matching with the seeds: post-2017
  seeds find post-2017 songs at .057 vs older songs .011; pre-2018 seeds (6
  playlists) find post-2017 songs at .016 vs older .012. No evidence that CLAP
  embeds post-2017 audio worse. `clap_plus` finds 0 of 2,272 hidden songs outside
  MPD (popularity prior), `clap_text` none at all. Limits: playlists are dated by
  their songs (YouTube Music has no creation date), 37% of tracks have a strict
  Deezer match, and pre-2018 cells are small.
- Remaining limits: the distractors are a random LAION-DISCO sample (39k
  candidates lost to failed preview downloads), and concept drift is measured
  only to 2017.
- Seasonal variation (seasons, holidays) is assumed covered by the data and is
  not tested.

## Field evaluation design and model revision

Due November 19, 2026, at 11:30pm. The assignment calls for revisions to the
offline evaluation, a two-page randomized field evaluation design, and an
end-to-end pilot with real participants.

- **Stack arm (2026-11-23, branch `feat/stack-arm`, not deployed).** The
  retrieval service can serve `stack` at `/recommend_stack` from a checksummed
  bundle (`evaluation_app/stack_service.py`); the study design is a deploy-time
  setting (`MLIP_STUDY_TREATMENT`/`MLIP_STUDY_CONTROLS`), and
  `evaluation_app.results` reports each design separately. DGX numbers (5.5 GB
  retrieval RSS, 28 s warm-up, p95 0.51 s) are in
  [AWS_OPERATIONS.md](AWS_OPERATIONS.md) section 8. The second pilot serves
  `clap_plus` from the same bundle mechanism instead (top entry).
- **Private CPU hosting (2026-11-19).** Playlist Lab is installed on
  `playlist-lab-migration` in `us-east-1` with the full 1.03 million-track
  HNSW catalog. All six serving files passed checksum verification. OpenRouter
  and team YouTube Music credentials are installed. EC2 synthetic paired checks
  passed both baseline assignments across supported input modes; a catalog-
  ineligible kept seed produced an empty retrieval continuation, as expected.
  [AWS migration plan](aws_migration_plan.md)
- **Public paired study (2026-11-19).** The existing CloudFront HTTPS address
  now serves the randomized two-panel app. The public page and session-state
  API respond; the study service is active and the retrieval preview is stopped.
  Public feedback uses `live.sqlite`; private acceptance and old preview data
  remain separate. The first pilot ran 2026-11-19 to 11-21 (41 sessions, results
  below); the second pilot uses the same database (top entry). Spandan deletes
  the database December 15 after reviewing the exports.
  [Public site and operations](aws_migration_plan.md#public-paired-study)
- **AWS operations handoff (2026-11-19).** [AWS_OPERATIONS.md](AWS_OPERATIONS.md)
  and `scripts/operations/` document fresh-terminal login, lifecycle, SSH,
  read-only live-data backup/export, credential checks, deployment rollback,
  diagnostics, and teardown. Verified live during the 2026-12-03 deploy (Instance
  Connect SSH, backup/export, credential check, rollback backup); remove any
  temporary SSH security-group rule after use.

### Evaluation app implementation (2026-11-18)

- **Ready locally.** The paired app opens with a participant-written text
  request, then accepts text plus playlist and playlist-only rounds. It compares
  retrieval with one baseline using randomized panel positions, a shared
  playlist, and mirrored feedback for matching recordings. It exposes a single
  recommender picker for team tests and exports per-participant keep rates,
  empty slots, unavailable panels, and skipped panels. Ratings at round five
  and at session end are optional and recorded separately.
- **Playback and search.** Public YouTube Music lookup supports songs outside
  the audio catalog. Search results mark available seed embeddings. YouTube
  embeds have a direct playback link and Deezer previews for eligible recordings.
  The YouTube Music baseline uses public playlist search for text-only requests
  and native suggestions from temporary private copies for playlist-only rounds.
  It skips combined requests. On November 19, the refreshed team-account
  credentials passed local and EC2 checks: each five-seed private-copy test
  returned 15 native suggestions and confirmed cleanup.
- **Validation.** Desktop and mobile Chromium rehearsals verified the two-panel
  layout, playback controls, mirrored Keep, restart persistence, and export.
  On EC2, synthetic sessions showed five songs per panel on opening rounds for
  both pairings; the YouTube Music panel skipped combined input, and the LLM
  pairing served combined input. With a catalog-eligible seed, both LLM and
  retrieval returned five playlist-only suggestions. The paired keep rate uses
  rounds with at least one song shown in each panel. Public HTTPS has passed
  page and session-state checks. Private synthetic acceptance data exported and
  analyzed successfully; the first pilot then exercised the real participant flow.
- **Handoff.** Setup in [README](../README.md#evaluation-app), choices in
  [assumptions and decisions](../assumptions_and_decisions.md), and unresolved
  study inputs in [questions](../questions.md).

- **Participant results analysis (2026-11-19, Spandan).**
  `evaluation_app.results` validates JSON exports and produces participant-level
  paired keep-rate comparisons, baseline summaries, screening counts, and
  diagnostic feedback/coverage metrics as JSON plus optional CSV. Live and
  rehearsal cohorts are separate; six focused tests pass, and the existing
  rehearsal export was analyzed. Since 2026-12-03 it also scores the single
  setup per turn (intention to treat, within request mode).
  [Usage and metric definitions](../README.md#analyze-participant-results)

### Pilot work

- [x] End-to-end participant pilot through public HTTPS (paired, retrieval vs
  one baseline; 2026-11-19 to 11-21).
- [x] Export and analyze (export 2026-12-03, gitignored:
  `data/evaluation_app/live-exports/export-20261203T054535Z-0dLra9/`, with
  `pilot1-metrics.json`). Screening: 41 sessions, 31 included, 10 incomplete.
  Retrieval kept fewer songs than both baselines (mean of per-participant keep
  rates over paired rounds; gap in points, session-bootstrap 95% CI):
  vs LLM 16.1% vs 48.8%, 14 participants, 49 rounds, gap -32.7 [-43.9, -22.5],
  13 of 14 favour the LLM; vs YouTube Music playlist search 16.1% vs 34.0%,
  17 participants, 47 rounds, gap -17.8 [-30.5, -6.5]. Mean final rating 3.84
  (n = 31). Pooled over rounds, the gap vs the LLM is largest on text-only
  requests (15.7% vs 55.7%) and smallest on playlist-only ones (15.4% vs 16.9%).
- [x] Field evaluation writeup with outcomes and power (Overleaf
  `field_evaluation.tex`, submitted with the 29 sessions available on
  2026-11-20). With the final 31 sessions, the per-comparison sample size for a
  ten-point gap at 80% power (two-sided paired t, alpha 0.025) is 48 sessions
  vs LLM (SD 21.7 points; 40 in the writeup) and 73 vs YouTube Music (SD 27.1).
- [ ] Second pilot (`clap_plus`, single screen, 2026-12-03 to 12-08): export and
  analyze after it closes (top entry).
- [ ] Delete the live database December 15 after reviewing both exports (Spandan).

## 2026-10-30 — Prompt-only playlist-search baseline scored

- **Ready:** `baselines/playlist_search.py` uses each original prompt to search
  public YouTube Music community playlists. Fixed before scoring: inspect 20
  results, exclude the prompt's three reference playlists, retain the first five
  distinct remaining playlists, and inspect at most 100 tracks per playlist.
  Reuse the existing cleaning rules (including the 15-minute cap); rank by the
  number of playlists containing a song, breaking ties by video ID. No tuning.
- **Results (@5, 20 prompts):** precision **0.02**, hit rate **0.10**, NDCG
  **0.0170**: two reference-song matches in 100 slots. Ambient and bossa-nova
  prompts have no eligible candidates; the punk prompt returns no search
  results. All three count as misses. The zero-shot LLM remains ahead at
  precision **0.04** and hit rate **0.15**.
- **Artifacts:** [predictions](../predictions/playlist_search_v1.json),
  [evaluation and run settings](../results/playlist_search_v1.json). Search and
  playlist snapshots remain local in
  `data/youtube_music/playlist_search/v1/snapshot.json` (93 unique playlists).
  Ten slots are exported for evaluator compatibility; unfilled slots are
  padded with non-song IDs. All 20 prompts are scored with the shared evaluator.
- **Validation and limits:** 29 baseline/YouTube Music tests pass; a cache audit
  reproduces every prediction and verifies reference exclusion and filtering.
  Results use live search on October 30 and the frozen reference pools, with
  incomplete positives and a 100-track collection cap. Platform search order
  is opaque; the added song-ranking rule uses no learned model.

## 2026-10-29 — Prompt + playlist CLAP fusion scored (Spandan)

- **Ready:** `experiments/retrieval/run_playlist_conditioned.py` fuses a CLAP
  text embedding of a per-source prompt with the mean seed CLAP vector (prompt
  weight 0.5), retrieves from the embedded reference pool, then reranks by seed
  similarity (seed weight 0.25). No training. Prompts in
  `partial_examples/v3/prompt_inputs.json` were written by hand from visible seed
  metadata (`build_partial_prompts.py`); the 5- and 20-seed inputs of a source
  share one prompt. It reads only `ytm-eval/clap.npz`; the run report records
  missing seed vectors and prompt-only fallbacks.
  [Predictions](../predictions/prompt_playlist_clap_fusion.json),
  [evaluation](../results/prompt_playlist_clap_fusion.txt); usage in README.
- **Results (@5, five/twenty seeds):** precision **0.11 / 0.07**, hit rate
  **0.25 / 0.20**, NDCG **0.1182 / 0.0851**, below seed-only CLAP at both sizes.
- **Limitations:** one weight setting; same reference-pool ceiling as seed-only
  CLAP (26/40 inputs have any reachable hidden song).

## 2026-10-29 — Seed-only CLAP retrieval scored (Ayush)

- **Ready:** `experiments/retrieval/run_seed_only.py` mean-pools seed CLAP
  vectors and ranks the embedded reference pool (2,003 songs) by cosine
  similarity, excluding seeds; no text, no training, NumPy only. It overlays
  `ytm-eval/clap.npz` with `ytm-eval/seed-youtube-clap.npz` (both under
  Kartik's Babel embeddings directory), so all 500 seed slots have vectors.
  [Predictions](../predictions/seed_only_clap_v1.json),
  [evaluation](../results/seed_only_clap_v1.txt).
- **Results (@5, five/twenty seeds):** precision **0.14 / 0.08**, hit rate
  **0.35 / 0.20**, NDCG **0.1442 / 0.0881**. Hits concentrate in examples
  3, 12 and 32; only 26/40 inputs have any hidden song among the embedded
  candidates, so the candidate pool caps every pool-based method.
- **Superseded (2026-11-22):** pool-based variants were replaced by full-catalog
  methods in the harness (popularity rerank, co-occurrence); Radio Pool is
  excluded as unfair, so its candidates were not reranked.

## 2026-10-29 — Partial-playlist seed embeddings complete (Kartik)

- **Dataset:** the 40 five-/twenty-song partial inputs contain 399 distinct seed
  video IDs; the twenty-song input includes its paired five seeds. All **399**
  now have 512-D CLAP vectors: 160 from matched Deezer previews in
  `/data/user_data/ksnair/mlip/embeddings/ytm-eval/clap.npz` and 239 in the
  separate `seed-youtube-clap.npz` fallback cache. The fallback uses 237 YouTube
  video segments and two iTunes previews for unavailable videos; 236 staged
  clips were embedded together on CPU with no decode failures. All 40 inputs
  have seed vectors. Clips and provenance remain on Babel under
  `/data/user_data/ksnair/mlip/embeddings/seed-youtube-clips/`; pilot scripts
  remain local under `data/retrieval/seed-smoke/`, not in the Git handoff.
- **Planned retrieval inputs:** text only uses text embeddings; seeds only uses
  playlist-song embeddings. With both inputs, compare text-dominant combined
  embeddings for first-stage retrieval against text-only first-stage retrieval
  followed by seed-based reranking. Compare seed-similarity and diversity-aware
  rerankers while preserving text relevance when the request conflicts with the
  existing playlist. These combined-input methods are not implemented or scored.
- **Follow-up:** seed-only and text-plus-seed retrieval were scored (entries
  above) and then in the full-catalog harness, which reads the seed vectors
  directly (`ytm-test`). The slowed-and-reverb iTunes match has a duration
  mismatch with its original YouTube upload, accepted for this pilot.

## 2026-10-28 — Prompt-only retrieval infrastructure and modeling progress (Harsh)

- **Shared:** CPU FAISS exact/IVF/HNSW search, validated catalog loading,
  checksummed index persistence, retained benchmark predictions, frozen query
  encoding, and audited MPD snapshot preparation in `retrieval/`,
  `spotify/scripts/embed_text_queries.py`, and `scripts/validation/audit_retrieval.py`.
  Recording-level metrics live in `evaluation/recordings.py`; the run-specific
  scorer is separate in `experiments/retrieval/score_mpd_retrieval.py`.
  Commands/setup: [README](../README.md) and source docstrings.
- **Search benchmark:** 1,025,994 audio-covered MPD tracks (512-D CLAP),
  20 frozen development prompts, six builds / 24 settings, four CPU threads
  on Babel-v9-20 (EPYC 7313), ten warm repetitions per query. Exact search p95
  **75.96 ms**; HNSW M=16 / efConstruction=100 / efSearch=512 p95 **1.31 ms**,
  ANN recall@5/@100 **0.990 / 0.9815**, serialized index **2.095 GiB**, build
  **138.4 s**. Encoding/loading/IO are excluded. ANN recall measures recovery
  of exact neighbors; these provisional settings do not establish song relevance.
- **Raw CLAP quality check:** upstream metadata-derived ISRC matching covers
  **698 / 4,485** per-prompt reference-recording memberships (15.6%). All
  24 trials have zero precision/hit rate/NDCG at 5 and 10; unmatched references
  remain in scoring. The prompt-only LLM rescored with the same identity policy
  has P@5 **0.04**, NDCG@5 **.0330**. This diagnostic inherits matching errors,
  limited catalog coverage and incomplete reference positives. A metadata-only
  assistant review of exact top-two outputs found 17 plausible, nine poor fits,
  14 uncertain; no audio was auditioned.
- **Completed exploratory comparisons (code/results remain local):** metadata
  and training-playlist-title supervision improve held-out-title member recovery:

  | Method | HR@10 | NDCG@10 |
  |---|---:|---:|
  | Frozen CLAP text → audio (pilot diagnostic) | 0.27% | .0002 |
  | Frozen E5 metadata | 7.70% | .0284 |
  | Learned E5 query/song projections | 20.68% | .0422 |
  | Song title profiles + hard negatives | 30.17% | .0650 |
  | Song/artist profiles + hard negatives + semantic anchor | 31.24% | .0775 |
  | Matched song-only control | 31.24% | .0713 |
  | E5 title-neighbor membership counts | 33.84% | .0853 |

  HR@10 counts titles with at least one known member in ten results; NDCG@10
  also rewards rank and multiple recovered members. Full supervision:
  621,870 training playlists, 12,704 normalized titles,
  13.78M title–song links; evaluation uses 1,117 validation titles and the same
  1.03M candidates. Exact normalized titles are disjoint across 80/10/10
  splits; songs overlap and near-duplicate titles remain. Checkpoint selection
  uses 512 validation titles; many settings were tuned on validation. No test
  ranking scores exist for the 1,102 test titles. These exploratory single-run
  membership scores are distinct from the YouTube prompt-reference proxy.
- **Prompt behavior:** the highest membership score still produces generic pop
  for some Hindi/bossa/instrumental requests. A soft-facet/audio hybrid's top-two
  review on the 20 repeatedly seen prompts found **32 broadly reasonable,
  one poor fit, seven uncertain** (assistant review, no listening/blinding).
  Mood and combined constraints remain unreliable. A metadata-only extension
  reaches all **2,262,292 MPD tracks**, but still fails “90s Bollywood romance”;
  verified release-year/language fields are unavailable. Learned/hybrid models
  use exact GPU scoring and sparse associations; their ANN indexes are not built.
- **Acoustic-attribute results:** linear classifiers over frozen audio,
  plain E5 metadata, or both learn instrumental/vocal, low/high energy and
  sad/happy scores from repeated training-title evidence (at least two supporting
  memberships, none for the opposite class). Display-artist groups are disjoint
  between training and validation; checkpoints use that same validation set.

  | Weak attribute labels | Validation tracks | Audio AUROC | Audio + metadata AUROC |
  |---|---:|---:|---:|
  | Instrumental / vocal | 2,875 | .9961 | .9964 |
  | Low / high energy | 7,704 | .9712 | .9729 |
  | Sad / happy | 536 | .8824 | .9003 |

  These measure agreement with noisy playlist-derived labels, not listening-based
  accuracy, prompt relevance or an independent test. Energy/mood labels use
  model-selected descriptive training titles; the vocal labels use explicit form
  cues. Features exclude title-derived song profiles.
- **Vocal-form and prompt checks:** on four constructed vocal-form requests, the
  audio vocal head changes the piano/guitar singer suggestions while preserving
  the two instrumental pairs. The guitar-with-vocals example now returns Calum
  Graham's *Half Your Heart* and *Billie Jean*. Descriptive-title routing plus
  acoustic heads changes the seen dreamy-drive pair from *Sail* / *Riptide* to
  *Skinny Love* / *Intro*, and mellow jazz to *In A Sentimental Mood* /
  *Summertime*. These are non-blind metadata inspections without listening;
  the earlier 32/40 hybrid review does not score this new recipe.
- **Completed follow-ups:** 41 contrasting-energy title pairs yield HR@10
  **31.07% / NDCG .0747**, versus the semantic baseline's **31.24% / .0775**.
  Sampled-positive loss falls to **11.46% / .0330** (repeated evidence:
  **17.73% / .0462**). Descriptive-title sampling reaches **30.26% / .0739**
  overall and HR@10 **30.81%** on 185 model-selected descriptive validation
  titles (baseline **29.19%**). Title-count retrieval gets **43.78%** on that
  slice; 14/185 titles have a training title with the same word bag. The slice
  was used for selection and is not independent quality evidence. Audio gating,
  LoRA, sentence wrappers, synthetic conjunctions, centering, title filtering and
  reranking have not established a better full-prompt method.
- **Integration and remaining failure:** the local experimental CLI's acoustic
  recipe ran on both the 1.03M audio-covered and 2.26M full-MPD catalogs.
  Missing-audio tracks receive neutral acoustic scores. The full catalog still
  returns Barenaked Ladies — *One Week* and Hootie & the Blowfish — *Only Wanna
  Be With You* for “90s Bollywood romance,” a clear genre/language failure.
  A routing correction preserves exact Hindi/Bollywood facet matches previously
  excluded by descriptive-title selection; its backend rerun still fails. The
  full CLI passed before that correction and has not been rerun afterward.
- **Still exploratory:** acoustic-query scoring, descriptive-title routing,
  calibrated attribute fusion and compound-constraint handling. The 24 contrasting
  development requests measure response sensitivity, not correctness. No final
  recipe, independent relevance estimate or test ranking score is available.
- **Local artifacts:** active code is in `playlist_model/` in
  `/home/hpoonia/mlip-text-music-retrieval` (separate from shared `retrieval/`).
  Login-readable summaries/results: `/home/hpoonia/mlip/data/retrieval/mpd-v1/`
  and `data/retrieval/overnight/` (`experiments.csv`, `full-results/`,
  `constraint-diagnostic/`, `top2-review.md`). Attribute evidence is in
  `vocal-attribute/results.json`, `energy-attribute/results.json`, and
  `mood-attribute/results.json`; slice/review evidence is in `validation-slices.md`
  and `constraint-diagnostic/{development-comparison,vocal-review}.md`.
  Large snapshots/indexes are under
  `/data/user_data/hpoonia/mlip/retrieval/mpd-v1/`; model features/checkpoints
  under `/data/user_data/hpoonia/mlip/overnight/`. These are Babel-local,
  gitignored artifacts; no datasets, weights or live run logs are added here.
- **Superseded (2026-11-22):** model selection, comparable baseline evaluation
  and seed-conditioned modeling moved to the full-catalog harness (stack,
  `clap_plus`); the ML milestone writeup was submitted. No constraint-focused
  listening review was done.

## 2026-10-26 — CLAP audio embeddings for MPD and eval songs (Kartik)

- **Ready:** 1,028,385 CLAP vectors (`laion/larger_clap_music_and_speech`, 512-D,
  L2-normalized, 30 s Deezer previews; text queries embed into the same space).
  Stored on Babel under `/data/user_data/ksnair/mlip/embeddings/`, not in Git.
  - **Eval songs** (`ytm-eval/`): 2,391 of 5,958 unique video IDs in the v3
    partial inputs and v2 reference pools. `clap.npz` is keyed by video ID;
    `deezer_map.json` records the Deezer ID, ISRC, and match evidence per song.
    Built by `spotify/scripts/map_eval_deezer.py`.
  - **Spotify MPD** (`mpd-full/clap/`): 1,025,994 of 2,262,292 unique tracks
    (45%), keyed by Spotify track ID. Built by `spotify/scripts/mpd_pipeline.py`;
    details in [mpd_dataset.md](mpd_dataset.md).
- **Limitations:** matching is by title/artist/duration metadata (no ISRCs from
  YouTube or MPD), so unmatched songs are not necessarily missing from Deezer.
  Eval coverage is 76% for official audio, 41% for music videos, and ~0% for
  user uploads. Only **29% of hidden partial songs** are covered, so scores on
  covered songs are biased toward official audio. Full overlap between eval songs
  and MPD is not computed; the prompt-reference subset is audited above.
- **Follow-up:** seed-conditioned evaluation was done (seed-only CLAP, harness).
  The v2 matching policy in `spotify/src/mpd.py` (+~19% on a no-match sample) is
  implemented but not run over MPD; the catalog stays frozen for comparability.

## 2026-10-05 — Evaluation pipeline and continuation baselines scored (Spandan)

- **Ready:** `evaluation/evaluate.py` + `evaluation/metrics.py` score predictions
  (`{example_id: [video_ids]}`) against hidden songs in
  `partial_examples/v3/dataset.json` by exact video ID: precision, recall, hit
  rate, MAP, NDCG at K = 1 and 5, plus R-precision, reported per seed count.
- **Baselines:** non-ML seed co-occurrence over the reference-pool playlists
  (`baselines/`) and native YouTube Music suggestions
  (`youtube_music/scripts/run_ytm_baseline.py`), both on all 40 inputs.
- **Results (@5, five seeds / twenty seeds):** YouTube Music precision 0.13 / 0.08,
  hit rate 0.40 / 0.30, NDCG 0.15 / 0.08; co-occurrence precision 0.06 / 0.08,
  hit rate 0.15 / 0.20, NDCG 0.07 / 0.08. Full tables:
  `ytm_baseline_result2.txt`, `cooccurrence_baseline_result2.txt`.
  `cooccurence_baseline_result.txt` is an earlier twenty-input result, retained
  for reference rather than the current comparison.
- **Limitations:** recall is near zero because hidden sets are large (8–264
  songs); exact-ID matching misses alternate uploads; co-occurrence only knows
  songs in the 60 reference playlists.
  Before LLM scoring, handle short/empty outputs: the current evaluator rejects
  lists shorter than five and skips empty ones. Saved predictions preserve the
  reported co-occurrence run; harness methods break ties by popularity, then row.

## 2026-10-05 — Zero-shot LLM baseline scored (Ayush)

- **Ready:** Qwen3.8 27B via OpenRouter on the ModelRun host (fp4; temperature 0,
  structured JSON, prompt `v1`, one run). Prompt-only requests and five-seed
  inputs used the free tier (`qwen/qwen3.8-27b:free`); the free tier was gone
  before the twenty-seed run, so ids 21–40 used the paid model pinned to ModelRun
  (`--provider ModelRun`, $0.11). The model returns titles/artists, resolved to
  video IDs by public YouTube Music search (title + artist match). 20 songs are
  requested per prompt (top 10 kept) and 10 per partial input (top 5 kept).
- **Artifacts:** raw responses and run files in `data/llm/runs/qwen3.8-27b-v1/`
  (free) and `data/llm/runs/qwen3.8-27b-modelrun-v1/` (paid);
  [`predictions/llm_qwen.json`](../predictions/llm_qwen.json) (all 40 partial
  inputs) and [`predictions/llm_qwen_prompt_only.json`](../predictions/llm_qwen_prompt_only.json),
  built by `llm/scripts/export_predictions.py`, which pads short or empty lists
  so missing places score as misses. Prompt-only scoring:
  `evaluation/evaluate_prompt_only.py` (relevant = in any of the prompt's three
  reference playlists). Result tables: `llm_baseline_result.txt`,
  `llm_prompt_only_result.txt`.
- **Results (@5, five/twenty seeds):** precision **0.02 / 0.02**, hit rate
  **0.10 / 0.05**, NDCG **0.0158 / 0.0173** (4 hits in 200 places). Prompt-only:
  precision 0.04, hit rate 0.15, NDCG 0.0330; counting any matching upload as a
  hit raises prompt-only NDCG to 0.069 (continuation unchanged).
- **Limitations:** 68% (prompt-only) and 49% / 52% (five/twenty seeds) of
  suggestions resolve; 9 of 40 partial inputs end with no usable song. Failures
  are invented or misattributed songs, duplicates, and repeated seeds; classical
  credits rarely resolve. Temperature 0 is not repeatable on these endpoints (a
  rerun of examples 11–20 shared 0–4 of 10 songs), so single-run scores are noisy.
- **Follow-up:** prompt + seeds generation exists as the Playlist Lab `llm` arm
  (participants write the request) but is not scored offline; prompt
  constraint/validity checks were not pursued. A local DeepSeek V4 Flash run
  (`--backend local`, `data/llm/runs/deepseek-local-v1/`) covers only the 20
  prompts and five-seed ids 1–20, so it is **excluded from the model
  comparison**: do not report it in results tables.

## 2026-10-05 — Datasets and collection pipelines ready (Harsh)

- **Prompt-only dataset:** 20 prompts, 60 reference playlists (three per prompt),
  4,603 playlist-track memberships, and 4,475 distinct video IDs. Tracks,
  provenance, selection caveats, and displayed views for 59 playlists are saved;
  aggregate likes/saves are unavailable.
- **Partial-playlist dataset:** twenty sources, each with 5-song and 20-song inputs
  (40 records/private copies). The 20-song input includes its original five seeds;
  all remaining eligible source songs are hidden for each size. Hidden counts vary:
  23–264 for five seeds (1,532 total), 8–249 for twenty seeds (1,232 total).
  Original five-song copies/splits are unchanged; twenty larger copies are added.
  All copies belong to `mlip.team0@gmail.com`, have neutral titles and empty
  descriptions, and contain exactly their seeds. Each record has a
  `created_playlist_id`; `source_example_id` pairs the two sizes and `seed_count`
  identifies the size. `example_id` 1–20 denotes five seeds, 21–40 twenty seeds.
  `model_inputs.json` excludes source metadata and hidden songs. Source playlist
  IDs are separate from prompt references; songs can overlap between datasets.
- **Pipelines:** public YouTube Music search/fetch, reproducible seed/hidden
  preparation, private-copy creation/verification, and suggestion fetching work.
  Reference reports rebuild offline from saved snapshots. Browser authentication
  is supported for account operations; public collection needs no login.
  Environment: `uv`, Python 3.12, pinned dependencies. Latest dataset checks:
  **21 YouTube Music tests passed**, all original five-song splits preserved, paired
  seed/hidden coverage and handoff ZIP integrity verified.
  [Browser-auth script](../youtube_music/scripts/setup_auth.py) parses pasted
  Copy as fetch (Node.js) input, tests authentication, and safely refreshes credentials.
  [Paired-copy generation script](../youtube_music/scripts/prepare_nested_partials.py)
  builds the 5/20-song setup, checks existing ownership, and checkpoints new copy IDs.
  Requests are paced; incomplete reads have bounded retries, rate-limit failures stop
  the run, and sanitized diagnostics are saved locally in `v3/errors.jsonl` when needed.
  Usage is in each script’s docstring.
- **Handoff:** [dataset ZIP](../datasets/baselines-v4.zip) and
  [SHA-256 manifest](../datasets/baselines-v4.manifest.json) are committed for
  teammates. Re-extract after pulling using the command in [README](../README.md)
  to replace stale local dataset IDs; extracted data stays gitignored. The ZIP contains
  no credentials.
  [Reference report](../data/youtube_music/references/v2/review.html) and
  [partial-playlist report](../data/youtube_music/partial_examples/v3/review.html)
  provide playlist links and contents/counts. Private copies require their
  owning account (`mlip.team0@gmail.com`); browser credentials must be shared separately,
  outside Git. The forty-input `dataset.json` and `model_inputs.json` are
  under `data/youtube_music/partial_examples/v3/`; original v2 files are retained. Script docstrings contain usage.
- **Limitations:** reference playlists are weak positives, not exhaustive gold
  songs. Curation uses metadata/track listings; individual audio suitability and
  release years are not verified. Matching currently uses exact video IDs,
  leaving alternate uploads, covers, and recording versions unresolved.
- **Other tooling:** earlier Spotify API/metadata tooling remains in
  `spotify/`; no interactive prototype is implemented.

## Earlier milestones (submitted)

Baselines (`baselines.tex`, graded), initial ML solution (`initial_ml.tex`, due
October 29) and their revisions are submitted; assignments in
[baselines](../milestones/baselines.md) and
[initial ML solution](../milestones/initial_ml_solution.md). Their open checklist
items were resolved by later work or dropped:

- Final method selection and a same-split comparison with baselines: the
  full-catalog harness selected the stack on mpd-dev and confirmed it on
  held-out mpd-test and ytm-test ([leaderboard](../results/autoresearch/leaderboard.md),
  2026-11-22 entry).
- Deployment bar (P@5 and Hit@5 primary, NDCG@5 reported) and split questions:
  answered in `field_evaluation.tex` ("Model metric and task metric", "Model
  selection and held-out data"); held-out split `mpd-test`; release years now
  come from ISRC and Deezer era labels.
- Continuation overlap with MPD: 13% of YTM hidden songs are in the catalog,
  with per-era coverage in [catalog_gap.md](../results/temporal/catalog_gap.md).
- LLM prompt + partial generation runs live as the Playlist Lab `llm` arm, not
  scored offline. Not pursued: LLM reranking over shared candidates and prompt
  constraint checks (instrumental, language, era).
- Unverified here: instructor/TA access to the GitHub repository.
