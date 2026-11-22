# Word usage: post-2017 music terms in MPD titles and CLAP text retrieval (full+pool)

Train titles: 996,000. Title counts are normalised substring / whole-token matches. Post-2017 share = share of the top 50 distinct recordings labelled 2018+ (trend / paraphrase).

| term | titles (substr) | titles (token) | top-10 sim term | top-10 sim paraphrase | post-2017 isrc | post-2017 deezer | Jaccard top-50 |
|---|---|---|---|---|---|---|---|
| phonk | 0 | 0 | 0.587 | 0.638 | 0.00 / 0.08 | 0.00 / 0.00 | 0.00 |
| drift phonk | 0 | 0 | 0.532 | 0.682 | 0.02 / 0.02 | 0.00 / 0.00 | 0.00 |
| hyperpop | 0 | 0 | 0.672 | 0.589 | 0.08 / 0.02 | 0.00 / 0.00 | 0.00 |
| digicore | 0 | 0 | 0.575 | 0.625 | 0.08 / 0.06 | 0.00 / 0.00 | 0.00 |
| glitchcore | 0 | 0 | 0.571 | 0.493 | 0.02 / 0.02 | 0.00 / 0.00 | 0.03 |
| uk drill | 0 | 0 | 0.511 | 0.639 | 0.00 / 0.02 | 0.00 / 0.00 | 0.00 |
| emo rap | 0 | 0 | 0.609 | 0.625 | 0.00 / 0.06 | 0.00 / 0.02 | 0.00 |
| pluggnb | 0 | 0 | 0.497 | 0.637 | 0.02 / 0.10 | 0.00 / 0.00 | 0.00 |
| rage beats | 0 | 0 | 0.645 | 0.645 | 0.06 / 0.04 | 0.00 / 0.00 | 0.00 |
| amapiano | 0 | 0 | 0.587 | 0.694 | 0.02 / 0.00 | 0.00 / 0.00 | 0.00 |
| bedroom pop | 0 | 0 | 0.512 | 0.619 | 0.02 / 0.02 | 0.00 / 0.02 | 0.00 |
| lofi hip hop beats to study to | 0 | 0 | 0.719 | 0.721 | 0.02 / 0.08 | 0.00 / 0.02 | 0.05 |
| slowed and reverb | 0 | 0 | 0.596 | 0.550 | 0.12 / 0.06 | 0.08 / 0.04 | 0.05 |
| sped up songs | 0 | 0 | 0.570 | 0.464 | 0.06 / 0.10 | 0.00 / 0.00 | 0.00 |
| tiktok viral songs | 0 | 0 | 0.583 | 0.684 | 0.12 / 0.06 | 0.00 / 0.00 | 0.00 |
| cottagecore | 0 | 0 | 0.527 | 0.634 | 0.00 / 0.02 | 0.00 / 0.00 | 0.00 |
| dark academia | 0 | 0 | 0.607 | 0.671 | 0.04 / 0.02 | 0.00 / 0.00 | 0.00 |
| y2k aesthetic | 0 | 0 | 0.593 | 0.680 | 0.02 / 0.00 | 0.00 / 0.00 | 0.00 |
| main character energy | 0 | 0 | 0.486 | 0.665 | 0.00 / 0.04 | 0.00 / 0.00 | 0.00 |
| sad girl autumn | 0 | 0 | 0.615 | 0.655 | 0.02 / 0.02 | 0.00 / 0.00 | 0.01 |

## Paired trend - paraphrase (bootstrap over the 20 pairs)

| metric | mean diff [95% CI] |
|---|---|
| top10_sim | -0.051 [-0.085, -0.015] |
| post2017_share_isrc | -0.006 [-0.024, 0.011] |
| post2017_share_deezer | -0.001 [-0.006, 0.005] |
| post2017_share_known_isrc | -0.006 [-0.024, 0.011] |
| post2017_share_known_deezer | -0.210 [-0.500, 0.000] |
| Jaccard(trend, paraphrase) mean | 0.007 [0.001, 0.015] |
