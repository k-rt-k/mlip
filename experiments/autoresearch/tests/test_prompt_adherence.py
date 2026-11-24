import numpy as np

from evaluation_app.stack_parity import GENRES
from experiments.autoresearch import prompt_adherence as P


def test_genre_of():
    assert P.genre_of("mellow deep house songs for a sunrise run") == "deep house"
    assert P.genre_of("rainy day vibes") is None


def test_genre_agreement_toy():
    gv = np.eye(len(GENRES), dtype="float32")        # genre i = axis i
    store = np.zeros((3, len(GENRES)), "float32")
    store[0, 0] = store[1, 0] = 1                     # rows 0,1 -> GENRES[0]
    store[2, 1] = 1                                   # row 2 -> GENRES[1]
    rows = {"a": [0, 2, -1], "b": [1, 1]}
    gen = {"a": GENRES[0], "b": GENRES[1], "c": None}
    # a: rows 0,2 -> 1 hit of 2; b: 2 rows, 0 hits; c skipped
    assert P.genre_agreement(rows, gen, store, gv, 3) == 0.25
    assert P.genre_agreement(rows, gen, store, gv, 1) == 0.5
    assert np.isnan(P.genre_agreement({}, gen, store, gv, 3))


def test_overlap():
    assert P.overlap([1, 2, 3, 4], [3, 4, 5, 6], 4) == 0.5
    assert P.overlap([1, 2, -1], [1, -1, 2], 3) == 2 / 3
    assert P.mean_overlap({"a": [1, 2]}, {"a": [1, 2]}, 2) == 1.0


def test_signature_and_examples():
    a = {"title_dup_sim": 0.9, "lam": 1}
    assert P.match_signature(a) == P.match_signature({"title_dup_sim": 0.9, "w5": 3})
    assert P.match_signature(a) != P.match_signature({})
    ex = P.build_examples(3, 0, ["x"])
    assert [e.example_id for e in ex] == ["adh-d:0", "adh-d:1", "adh-d:2", "adh-s:0"]
    assert all(e.split == "adherence" and not e.seed_ids and not e.hidden_keys for e in ex)
