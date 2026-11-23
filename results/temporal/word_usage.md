# Word usage: post-2017 music terms in MPD titles and CLAP text retrieval (full+pool)

Train titles: 996,000. Title counts are normalised substring / whole-token matches. Controls are pre-2017 genre terms frozen before scoring. Pool rows = top-50 recordings not in MPD (term / paraphrase).

| set | term | titles (substr) | titles (token) | top-10 sim term | top-10 sim paraphrase | Jaccard top-50 | pool rows in top 50 |
|---|---|---|---|---|---|---|---|
| trend | phonk | 0 | 0 | 0.587 | 0.638 | 0.00 | 0 / 0 |
| trend | drift phonk | 0 | 0 | 0.532 | 0.682 | 0.00 | 0 / 0 |
| trend | hyperpop | 0 | 0 | 0.672 | 0.589 | 0.00 | 0 / 0 |
| trend | digicore | 0 | 0 | 0.575 | 0.625 | 0.00 | 0 / 0 |
| trend | glitchcore | 0 | 0 | 0.571 | 0.493 | 0.03 | 0 / 0 |
| trend | uk drill | 0 | 0 | 0.511 | 0.639 | 0.00 | 0 / 0 |
| trend | emo rap | 0 | 0 | 0.609 | 0.625 | 0.00 | 0 / 0 |
| trend | pluggnb | 0 | 0 | 0.497 | 0.637 | 0.00 | 1 / 0 |
| trend | rage beats | 0 | 0 | 0.645 | 0.645 | 0.00 | 0 / 0 |
| trend | amapiano | 0 | 0 | 0.587 | 0.694 | 0.00 | 0 / 0 |
| trend | bedroom pop | 0 | 0 | 0.512 | 0.619 | 0.00 | 0 / 0 |
| trend | lofi hip hop beats to study to | 0 | 0 | 0.719 | 0.721 | 0.05 | 0 / 1 |
| trend | slowed and reverb | 0 | 0 | 0.596 | 0.550 | 0.05 | 5 / 6 |
| trend | sped up songs | 0 | 0 | 0.570 | 0.464 | 0.00 | 5 / 0 |
| trend | tiktok viral songs | 0 | 0 | 0.583 | 0.684 | 0.00 | 0 / 0 |
| trend | cottagecore | 0 | 0 | 0.527 | 0.634 | 0.00 | 0 / 0 |
| trend | dark academia | 0 | 0 | 0.607 | 0.671 | 0.00 | 0 / 0 |
| trend | y2k aesthetic | 0 | 0 | 0.593 | 0.680 | 0.00 | 0 / 0 |
| trend | main character energy | 0 | 0 | 0.486 | 0.665 | 0.00 | 0 / 0 |
| trend | sad girl autumn | 0 | 0 | 0.615 | 0.655 | 0.01 | 0 / 0 |
| control | dubstep | 1199 | 1199 | 0.675 | 0.675 | 0.08 | 0 / 0 |
| control | grunge | 234 | 234 | 0.554 | 0.551 | 0.00 | 0 / 0 |
| control | shoegaze | 46 | 46 | 0.579 | 0.353 | 0.00 | 0 / 1 |
| control | chillwave | 70 | 70 | 0.673 | 0.604 | 0.00 | 0 / 0 |
| control | crunk | 162 | 162 | 0.569 | 0.618 | 0.00 | 0 / 0 |
| control | trip hop | 94 | 94 | 0.684 | 0.674 | 0.03 | 0 / 0 |
| control | disco | 1373 | 567 | 0.631 | 0.631 | 0.00 | 0 / 0 |
| control | bossa nova | 98 | 98 | 0.712 | 0.677 | 0.02 | 0 / 0 |
| control | ska punk | 27 | 27 | 0.622 | 0.685 | 0.00 | 0 / 0 |
| control | tropical house | 128 | 128 | 0.698 | 0.668 | 0.01 | 0 / 0 |

## Term - paraphrase differences: trend vs control (bootstrap over pairs)

| metric | trend pairs | control pairs | trend minus control |
|---|---|---|---|
| top10_sim | -0.051 [-0.085, -0.015] | 0.026 [-0.014, 0.073] | -0.077 [-0.136, -0.022] |
| post2017_share_pool_isrc | - | - | - |
| post2017_share_pool_deezer | - | - | - |
| Jaccard(term, paraphrase) (level, not a difference) | 0.007 [0.001, 0.015] | 0.014 [0.002, 0.031] | -0.006 [-0.025, 0.008] |

Post-2017 share among pool rows is computed only when >= 10 pool rows carry that era label (else '-'). Catalog base rate of ISRC-2018+ labels on MPD rows (registration noise): 0.034.

## mpd-dev prompt mode (title signal vs CLAP text)

| method | P@5 |
|---|---|
| title_match | 0.1399 [0.1310, 0.1498] |
| clap_text | 0.0001 [0.0000, 0.0003] |
