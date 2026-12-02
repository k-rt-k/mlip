# Embedding drift: where newer songs sit in CLAP audio space

Groups by ISRC era, up to 5,000 songs each. MPD = full catalog rows; DISCO = LAION-DISCO-12M songs not in MPD, same Deezer-preview + pinned-CLAP pipeline (pre-2018 from the control sample of dropped out_of_era candidates, 2018+ from the post-2017 extension). **The pre-2018 DISCO control is not embedded yet, so era and selection are confounded in every DISCO row.** DISCO-vs-DISCO holds selection fixed; MPD-vs-DISCO mixes era with selection (2017 playlist popularity vs YouTube Music play counts). Probe AUC: 5-fold logistic regression, range over folds (0.5 = indistinguishable). NN cosine: nearest full-catalog row with cosine <= 0.99 (drops the song itself and other copies), artist-group bootstrap CIs. Spread: mean pairwise cosine within the group.

| group | n | centroid cos to MPD 2014-17 | probe AUC vs MPD 2014-17 | probe AUC vs DISCO 2014-17 | NN cosine to catalog | spread |
|---|---|---|---|---|---|---|
| MPD <=2009 | 5000 | 0.9358 | 0.819 [0.812, 0.823] | - | 0.927 [0.926, 0.928] | 0.339 |
| MPD 2010-13 | 5000 | 0.9864 | 0.673 [0.655, 0.700] | - | 0.926 [0.925, 0.927] | 0.323 |
| MPD 2014-17 | 5000 | 1.0000 | - | - | 0.930 [0.929, 0.931] | 0.371 |
| MPD 2018+ | 5000 | 0.9685 | 0.705 [0.682, 0.718] | - | 0.927 [0.925, 0.928] | 0.340 |
| DISCO 2018-20 | 5000 | 0.9598 | 0.741 [0.725, 0.752] | - | 0.924 [0.923, 0.925] | 0.384 |
| DISCO 2021+ | 5000 | 0.9261 | 0.815 [0.798, 0.826] | - | 0.920 [0.919, 0.921] | 0.403 |

## Centroid cosine between groups

|  | MPD <=2009 | MPD 2010-13 | MPD 2014-17 | MPD 2018+ | DISCO 2018-20 | DISCO 2021+ |
|---|---|---|---|---|---|---|
| MPD <=2009 | 1.0000 | 0.9705 | 0.9358 | 0.9771 | 0.8683 | 0.8208 |
| MPD 2010-13 | 0.9705 | 1.0000 | 0.9864 | 0.9788 | 0.9288 | 0.8885 |
| MPD 2014-17 | 0.9358 | 0.9864 | 1.0000 | 0.9685 | 0.9598 | 0.9261 |
| MPD 2018+ | 0.9771 | 0.9788 | 0.9685 | 1.0000 | 0.9384 | 0.9073 |
| DISCO 2018-20 | 0.8683 | 0.9288 | 0.9598 | 0.9384 | 1.0000 | 0.9933 |
| DISCO 2021+ | 0.8208 | 0.8885 | 0.9261 | 0.9073 | 0.9933 | 1.0000 |
