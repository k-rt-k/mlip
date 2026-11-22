# Autoresearch leaderboard

Generated from `leaderboard.jsonl`; best row per (mode, split, catalog) by precision@5 among clean rows whose split and catalog hashes match the current files. Do not edit by hand.

Test touches logged: 4

Dirty rows excluded: 0. Stale rows excluded (split/catalog hash): 13.

| mode | split | catalog | name | precision@5 | hit_rate@5 | ndcg@5 | recall@50 | pop_median@5 | pop_p10@5 | obscure_share@5 | artist_unique@5 | test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| both | mpd-dev | full | deployed_fusion-both | 0.0005 [0.0002, 0.0009] | 0.0025 [0.0008, 0.0045] | 0.0006 [0.0001, 0.0011] | 0.0002 [0.0001, 0.0003] | 7.9685 [7.0721, 8.9567] | 1.9294 [1.8237, 2.0519] | 0.7399 [0.7301, 0.7499] | 0.9738 [0.9703, 0.9770] | no |
| prompt | mpd-dev | full | clap_text-prompt | 0.0001 [0.0000, 0.0003] | 0.0005 [0.0000, 0.0015] | 0.0001 [0.0000, 0.0002] | 0.0001 [0.0001, 0.0002] | 5.4450 [4.7614, 6.2206] | 1.6528 [1.5490, 1.7807] | 0.7861 [0.7763, 0.7957] | 0.9640 [0.9594, 0.9683] | no |
| prompt | mpd-dev | sub | clap_text-prompt-sub | 0.0021 [0.0013, 0.0031] | 0.0095 [0.0060, 0.0138] | 0.0020 [0.0012, 0.0030] | 0.0010 [0.0007, 0.0012] | 86.4415 [80.7759, 92.4822] | 23.4121 [21.9244, 25.0099] | 0.2143 [0.2047, 0.2229] | 0.9588 [0.9543, 0.9628] | no |
| seeds | mpd-dev | full | seed_centroid-seeds | 0.0101 [0.0082, 0.0122] | 0.0380 [0.0318, 0.0445] | 0.0105 [0.0085, 0.0129] | 0.0035 [0.0031, 0.0040] | 25.4475 [22.9864, 28.0081] | 4.7136 [4.2478, 5.3042] | 0.5561 [0.5466, 0.5653] | 0.9716 [0.9680, 0.9746] | no |
| seeds | mpd-dev | sub | seed_centroid-seeds-sub | 0.0286 [0.0249, 0.0326] | 0.1035 [0.0932, 0.1143] | 0.0296 [0.0257, 0.0338] | 0.0114 [0.0105, 0.0125] | 175.0012 [165.6846, 184.6116] | 50.1703 [47.8364, 52.7852] | 0.0873 [0.0824, 0.0927] | 0.9497 [0.9453, 0.9537] | no |
