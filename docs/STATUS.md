# Project Status

Scope: [SCOPE.md](SCOPE.md). Deliverables:
[final project topic](../milestones/final_project_topic.md),
[field evaluation design and model revision](../milestones/field_evaluation_design_and_model_revision.md),
[initial ML solution](../milestones/initial_ml_solution.md),
[baselines milestone](../milestones/baselines.md).

## 2026-11-26 — Multi-aspect dev set built and scored (Kartik)

- **Set.** `mpd-dev-multi`: pairs of MPD-dev playlists with unrelated titles merged into one request by
  the local Gemma model ("new rap" + "Party Playlist" -> "Can you make me a party playlist with all the
  newest rap songs?"); ground truth is both playlists' hidden songs. 913 pairs, 1,826 examples; 177 pairs
  use only held-out-bucket titles for title-out scoring. The model never declined a pair, so some pairs are
  weak ("Lift" + "music") and requests read as "A and B", not a strict intersection.
- **Title-out slice (177 pairs, own titles hidden), P@5.** Current stack .080; most-popular .099
  (+.020 [-.007, +.048]); adapter fallback alone .064; union matching .090 (+.010, n.s.); union +
  looser fuzzy threshold (`title_min_sim` 0.4) .109, **+.029 [+.008, +.049], passes the merge rule**.
  All 913 pairs: current .117, threshold 0.4 .152 (+.036 [+.024, +.047]), lower title weight -.023 /
  -.006, CLAP-only matching -.042. Both-playlist coverage (top 50 hits both) rises .186 -> .246, so the
  gain is not one-aspect routing. Prompt + seeds .326 / .328 (seeds dominate).
- **Reading.** With answers checked, the looser fuzzy title matching helps multi-aspect requests; the
  earlier objection to it came from CLAP genre agreement (`adherence-freetext.md`), a proxy without
  ground truth. Current stack is not clearly above most-popular on held-out-title pairs. Stack defaults
  unchanged pending a decision; held-out splits not touched.
- **Artifacts.** Branch `ar/multiaspect-dev` (from `ar/freetext-dev`); `experiments/autoresearch/multiaspect.py`;
  configs `mx-*.yaml`; pair cache `$MLIP_DATA/freetext/pairs-m1-gemma.jsonl`. Run `mx-out-union-ms0.4`
  reproduces exactly.

## 2026-11-24 — Free-text dev set built and scored (Kartik)

- **Set.** `mpd-dev-freetext`: each MPD-dev title rewritten by a local Gemma 4 26B model into a listener
  request ("chill" -> "Can you suggest some mellow tracks for relaxing at home?"), the playlist's songs as
  ground truth; the model sees only the title. 1,365 of 1,529 titles kept (names and random words
  skipped), 3,656 examples; 10.6% of rewrites still contain the title verbatim.
- **Current stack on free text: P@5 .065** (vs .140 on the raw titles); most-popular .044, adapter
  fallback alone .043, raw CLAP .000. Prompt + seeds .258, unchanged by any title-path option (seeds
  dominate).
- **Title path options (P@5 vs current, paired 95% CI).** Fuzzy + CLAP-embedding title matching
  (`title.title_match: union`) +.008 [+.005, +.013]; with a looser fuzzy threshold (`title_min_sim` 0.4)
  +.020 [+.014, +.026], still +.011 [+.001, +.022] when each request's own title is hidden (buckets 0,1).
  Lower title weight loses again (fallback blend at 0.8 -.008, adapter lam .7 -.004); CLAP-only title
  matching -.016. None changes P@5 on the raw MPD titles (threshold 0.4: -.0002).
- **Not adopted.** The looser threshold sends 217 of 220 descriptive prompts to a fuzzy title fragment
  and halves CLAP genre agreement (.325 -> .146, `results/autoresearch/adherence-freetext.md`): the
  rewrites carry one intent each (from short titles), so this set rewards fragment matching that
  multi-aspect requests ("Cheerful Hindi-language songs for a morning commute") do not. Union matching at
  default thresholds is the only option that helps on free text without hurting adherence (.300 vs
  .325), but it loses on raw titles with own title hidden (.075 vs .084). Stack defaults unchanged.
- **Artifacts.** Branch `ar/freetext-dev` (from `ar/fair-title-eval`);
  `experiments/autoresearch/freetext.py`; configs `ftx-*.yaml`, `mpd-union-ms0.4*.yaml`; rewrite cache
  `$MLIP_DATA/freetext/rewrites-v1-gemma.jsonl`. No held-out split touched. Missing: multi-aspect requests
  with ground truth.

## 2026-11-24 — Title path re-evaluated without own-title lookup (Kartik)

- **Question.** MPD-dev prompts are playlist titles that recur in training, so the stack's title
  co-occurrence path (95% of the text score when a title matches) is handed the answer. How much of its
  score is that, and does giving title co-occurrence less weight do better on a fair test? Offline only;
  stack defaults unchanged (default configs reproduce earlier predictions exactly), nothing deployed.
- **Fair test (title-out).** Titles in hash buckets 0,1 are removed from the title index; their playlists
  stay in co-occurrence; requests with those titles (392 dev playlists) can only match other titles or
  fall back to adapter A (trained without those titles). P@5 on those requests: current stack (with the adapter-A
  fallback) .123 with own title, **.084 without** (-.039 [-.056, -.021]); also dropping near-copy titles .080; adapter
  fallback for every request .051; most-popular .051. Prompt + seeds is unchanged (.243): seeds dominate.
- **Lower title weight did not help on this test.** Blending with raw CLAP or adapter similarity
  is flat at lam .7 (.084 / .080) and collapses to obscure songs below it (raw .044 / .005 at lam .5 / .3); blending with the
  popularity-reranked fallback list loses monotonically (.072 at 0.8, .068 at 0.5, .061 at 0.3);
  similarity-scaled weight .081 (lam .95) / .068 (lam .7), .070 with the fallback blend at 0.8; CLAP-embedding title matching .055, union .075; stricter
  fuzzy threshold .083/.078. No variant passes the merge rule, so no held-out split was touched.
- **Free-text guardrail disagrees in direction.** On 200 descriptive and 20 synthetic prompts
  (`results/autoresearch/adherence-fair-title.md`), fuzzy matching keeps one fragment of the request
  ("Cheerful Hindi-language songs for a morning commute" -> "morning commute"); CLAP-embedding matching
  picks whole-meaning titles ("reggae jams", "hiphop rap", "slow jazz") and lower title weight raises
  CLAP genre agreement (.325 current -> .406 with the fallback blend at 0.5). That metric is CLAP-based
  and MPD titles are short phrases, so neither test settles free-text quality; a free-text dev set with
  ground truth is the missing piece.
- **Artifacts.** Branch `ar/fair-title-eval` (from `ar/fallback-rerank`); stack options
  `title_exclude_buckets`, `title_dup_sim`, `title_blend: fallback`, `title.title_match: clap|union`,
  `title.lam_mode: sim`, `title.clap_query: adapter`; `experiments/autoresearch/prompt_adherence.py`;
  configs `experiments/autoresearch/configs/ft-*.yaml`; protocol in `docs/AUTORESEARCH.md`.

## 2026-11-24 — Learned fallback reranker tested offline (Kartik)

- **Question.** Can a learned second stage beat the fixed popularity re-rank (z(sim) + 8·log1p(occ))
  of the stack's unmatched-title text fallback? Offline only; no stack defaults changed, nothing deployed.
- **Setup.** Simulated fallback on MPD-dev titles in buckets 0,1 (392 playlists, 784 examples) that no
  adapter or reranker trained on. Adapter A `adapter-1ce3b88da806` trained without buckets 0-3; reranker =
  gradient-boosted trees over the top 1000 fixed-score candidates (adapter/CLAP similarity, popularity,
  artist, co-occurrence coherence; all leave-own-playlist-out), trained on bucket 2,3 titles.
- **Result (P@5, held-out titles).** Fixed re-rank with adapter A .051, most-popular .051, CLAP + re-rank
  .037, shipped adapter (trained on these titles) .066. Main regularised variant -0.004
  [-0.012, +0.005] vs the fixed re-rank; default trees -0.015 [-0.023, -0.006] (memorised training titles:
  +0.025 on them); ablations (no adapter / coherence / artist) -0.002 to -0.004, none significant. No learned
  reranker beats the fixed re-rank on unseen titles, where the fallback ties showing the most popular
  songs.
- **Implication.** Hidden songs are sparse in the candidates (~9% of them in the top 1000, about 8 per
  request), but an oracle reorder of the top 1000 would reach P@5 ~0.5. The gap is in the ranking signal,
  and prompt-only features of this kind did not close it on unseen titles. The shipped adapter's MPD gain
  over CLAP partly reflects having trained on these titles (adapter A also saw ~37% fewer distinct titles:
  9,701 vs 15,318). No held-out test split was touched.
- **Artifacts.** Branch `ar/fallback-rerank`; `experiments/autoresearch/{title_buckets.py,train_fallback_rerank.py,methods/fallback_features.py,methods/fallback_rerank.py}`;
  stack option `fallback: learned`; configs `experiments/autoresearch/configs/fb-*.yaml`; checkpoints in
  `$MLIP_DATA/autoresearch/checkpoints/` (adapter-1ce3b88da806, fallback-rerank-*).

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
  sampling only lowered P@5. Served as the Playlist Lab `stack` arm on branch
  `feat/stack-arm` (deployment-ready, not yet deployed; see Field evaluation).
- **Temporal study.** [results/temporal/summary.md](../results/temporal/summary.md)
  (`python -m experiments.temporal.run_all`). Newer songs are missing from the
  catalog (post-2017 YTM hidden songs present 1/111 by ISRC era vs 155/251 for
  <=2009). Within 2009-17, CLAP shows no era decline (declines larger than 13%
  in odds ruled out); the co-occurrence ranker ranks 2014-17 songs lower at
  equal popularity (OR 0.55-0.76). Adding the YTM eval pool recovers little (an
  upper bound: the pool is answer-enriched). Post-2017 trend terms never appear
  in MPD titles, and CLAP matches them less strongly than old genre names. The
  post-2017 encoder question stays unresolved for lack of hits.
- **Limits.** MPD "prompts" are playlist titles (97.8% match a training title),
  so free-text quality rests on the 20 YTM prompts. ISRC and Deezer agree on era
  about 76% of the time; ~70% of YTM hidden songs have no era label.
- **Report.** Draft in Overleaf `final_project.tex` (figures in
  `figures/final_project/`); needs an Overleaf compile and team review.

## Final project: temporal distribution shift (topic submitted 2026-11-20)

Committed study of the deployed retrieval arm, which ranks the MPD catalog
(playlists from January 2010 to November 2017) with a pinned CLAP encoder.
[Submitted answers](../milestones/final_project_topic.md). Analyses and report draft: Kartik.

- [x] Label catalog and reference songs with release dates (ISRC year + Deezer
  dates; `~/mlip-data/eras`, 2026-11-22).
- [x] Score retrieval by release era (hit rate, recall, catalog coverage),
  attribute losses to catalog vs encoder, and test word-usage shift
  ([results/temporal](../results/temporal/summary.md), 2026-11-22).
- [x] Draft the report: `final_project.tex` in the Overleaf project (study,
  figures, and the autoresearch model revision with its math; 2026-11-22).
- [ ] Compile and review the report in Overleaf (set `final_project.tex` as the
  main document; not compiled locally), and align it with the final-report rubric.
- Seasonal variation (seasons, holidays) is assumed covered by the data and is
  not tested.

## Field evaluation design and model revision

Due November 19, 2026, at 11:30pm. The assignment calls for revisions to the
offline evaluation, a two-page randomized field evaluation design, and an
end-to-end pilot with real participants.

- **Stack arm (2026-11-23, branch `feat/stack-arm`, not yet deployed).** The
  retrieval service serves `stack` at `/recommend_stack` from a checksummed
  bundle (`evaluation_app/stack_service.py`); the study design is a deploy-time
  setting (`MLIP_STUDY_TREATMENT`/`MLIP_STUDY_CONTROLS`), default `stack` vs
  `retrieval`, and `evaluation_app.results` reports each design separately.
  Deploy steps, rollback and DGX gate-4 numbers (5.5 GB retrieval RSS, 28 s
  warm-up, p95 0.51 s) are in [AWS_OPERATIONS.md](AWS_OPERATIONS.md) section 8;
  remaining: deploy, re-measure on m7i, private round per arm.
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
  Public feedback uses fresh `live.sqlite` with zero sessions at cutover;
  private acceptance and old preview data remain separate. The instance is
  running with no shutdown scheduled. Spandan facilitates the first two real
  sessions, owns the export after one or two days, and will delete the database
  December 15 after reviewing the export.
  [Public site and operations](aws_migration_plan.md#public-paired-study)
- **AWS operations handoff (2026-11-19).** [AWS_OPERATIONS.md](AWS_OPERATIONS.md)
  and `scripts/operations/` document fresh-terminal login, lifecycle, SSH,
  read-only live-data backup/export, credential checks, deployment rollback,
  diagnostics, and teardown. Local shell syntax and data-path review passed; live
  AWS verification awaits a usable `mlip` sign-in/network session.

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
  analyzed successfully; a real participant flow remains untested.
- **Handoff.** Setup in [README](../README.md#evaluation-app), choices in
  [assumptions and decisions](../assumptions_and_decisions.md), and unresolved
  study inputs in [questions](../questions.md). Participant sessions remain
  pending.

- **Participant results analysis (2026-11-19, Spandan).**
  `evaluation_app.results` validates JSON exports and produces participant-level
  paired keep-rate comparisons, baseline summaries, screening counts, and
  diagnostic feedback/coverage metrics as JSON plus optional CSV. Live and
  rehearsal cohorts are separate; six focused tests pass, and the existing
  rehearsal export was analyzed. No live participant outcomes are available yet.
  [Usage and metric definitions](../README.md#analyze-participant-results)

### Remaining pilot work

- [ ] Run an end-to-end participant pilot. Start with one completed session per
  pairing through public HTTPS; verify feedback and export from `live.sqlite`.
- [ ] After one or two days, export and analyze live results. Confirm the
  participant screening counts and delete the database December 15 after review.
- [ ] Finish the field evaluation writeup, including participant outcomes and
  the proposed full study's sample size and power.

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
- **Remaining:** fixed-setting pooling/diversity variants and CLAP reranking of
  Radio Pool candidates (needs vectors for those candidates).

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
- **Remaining:** make the fallback and cache-overlay path reproducible for
  teammates, then evaluate seed-only retrieval, text-plus-seed retrieval, and
  seed-based reranking. Embedding coverage does not establish recommendation
  quality; the slowed-and-reverb iTunes match has a duration mismatch with its
  original YouTube upload, accepted for this pilot.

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
- **Remaining:** independent constraint-focused review with audio listening,
  reliable recording metadata, final model selection and comparable baseline
  evaluation, seed-conditioned modeling, and the ML milestone writeup.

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
- **Remaining:** seed-conditioned embedding evaluation; the v2 matching
  policy in `spotify/src/mpd.py` (+~19% on a no-match sample) is implemented
  but not run over MPD.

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
  lists shorter than five and skips empty ones. Co-occurrence still needs a final
  deterministic tie-breaker; saved predictions preserve the reported run.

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
- **Remaining:** prompt + seeds generation (needs a written request per partial
  input); prompt constraint/validity checks. A local DeepSeek V4 Flash run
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

## Initial ML solution — current checklist

**Prompt-only retrieval owner:** Harsh; other items shared. **State:** search
infrastructure shared; learned retrieval remains exploratory. Due October 29; see the
[assignment](../milestones/initial_ml_solution.md). **Draft:** `initial_ml.tex` in
the Overleaf project (`baselines.tex` remains the baselines report).

- [x] Implement and benchmark exact/IVF/HNSW over the full audio-covered MPD catalog.
- [x] Audit recording-overlap coverage and raw-CLAP development recommendations.
- [x] Explore metadata/title-supervised retrieval and record validation comparisons locally.
- [ ] Select a final method with independent constraint/relevance evidence.
- [ ] Compare the chosen ML method and baselines on the same split and metric.
- [x] Score seed-conditioned retrieval on all 40 inputs: seed-only CLAP and
  prompt + playlist fusion (entries above).
- [ ] Milestone writeup: on precision@5 / hit rate@5, seed-only CLAP is above
  co-occurrence and the LLM, level with or below YouTube Music (0.14 / 0.35 vs
  0.13 / 0.40 with five seeds; 0.08 / 0.20 vs 0.08 / 0.30 with twenty).
- [x] Baselines grading received: proposal revisions, split, metric, and
  baseline descriptions meet expectations.
- [x] Revise baseline results (scored 1): the prompt-only playlist-search
  baseline excludes each prompt's three reference playlists and is scored on
  all 20 prompts (P@5 **0.02**, Hit@5 **0.10**); results added to the writeup.
- [ ] Revise the deployment bar (scored 1). Decided: precision@5 and hit
  rate@5 are primary, NDCG@5 still reported; the user study judges per-song
  acceptance, so song order is secondary.
- [ ] Answer split questions: reference playlists are weak positives, not
  ground truth; release years are unavailable (MPD playlists date from
  2010–2017); decide whether to grow the continuation set (grader: curation can
  be automated) and re-run baselines if so.
- [ ] Continuation overlap with MPD (on Babel): eval seeds/hidden songs in the
  embedded catalog and the reachable-hidden ceiling per input (max hit rate).
- [ ] Define a held-out split for continuation model selection.
- [ ] Compile the PDF and verify instructor/TA access to the GitHub repository.

## Baselines milestone — current checklist

### 1. Dataset and shared evaluation setup

**Owner:** Harsh (datasets/pipelines); Spandan (evaluation pipeline).

- [x] Collect prompt reference playlists and save reproducible snapshots.
- [x] Prepare partial examples, hidden answers, verified seed-only copies, and handoff.
- [x] Prepare plan for implementation and evaluation of baselines.
- [x] Shared evaluation pipeline for partial-playlist continuation (`evaluation/`).
- [x] Agree the reported split and constrained metric: precision@5 and hit rate@5
  primary, NDCG@5 also reported.

### 2. LLM baseline
**Owner:** Ayush. **State:** prompt-only (20) and seeds-only (all 40 partial inputs) generated and scored.

- [x] Implement and run prompt-only and seeds-only generation; record exact
  model/version, prompts, outputs, cost, and latency.
- [ ] Prompt + partial generation (deferred; request source TBD). Web search comparison is optional.
- [x] Implement and report prompt-only proxy evaluation (reference-playlist overlap).
- [ ] Prompt validity/constraint checks (e.g. instrumental, language, era).
- [ ] Resolve prompt + partial evaluation (**TBD**) or justify deferring performance claims.

### 3. Playlist-continuation baselines

**Owner:** Spandan. **State:** YouTube Music and co-occurrence scored on all
40 inputs. Radio Pool (per-seed radio aggregation) is excluded from the baseline
comparison as unfair: it relies on YouTube Music's recommender, which may have
learned from the hidden source playlists ([SCOPE](SCOPE.md)). Its code, predictions
and `datasets/radio-pool-v1.zip` remain.

- [x] Complete the YouTube Music continuation experiment on seed-only copies.
- [x] Implement and run the required non-ML baseline (seed-song co-occurrence).
  Prompt-based retrieval and LLM reranking are optional.
- [ ] LLM Rerank over the same candidates (deferred, separate baseline).
- [x] Score all comparable methods (including the LLM) on the same 40 inputs at K = 5.
- [ ] Report results, failures, and proxy limitations in the writeup.

### 4. Writeup and submission

**Owner:** shared. **State:** baselines report submitted and graded; its
revisions are due with the initial ML solution (above).
