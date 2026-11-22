"""Leave-own-playlist-out checks for ltr features on a toy train matrix.

Core property: features for playlist p with drop=p equal features computed with row p deleted.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from evaluation.catalog_store import CatalogStore
from evaluation.train_matrix import TrainMatrix
from experiments.autoresearch.methods import cooc, ltr_features as lf, title

N_TRACKS = 8
PLAYLISTS = [("rock", [0, 1, 2, 3]), ("Rock!", [0, 1, 4]), ("rock", [1, 2, 5]),
             ("chill", [3, 4, 6]), ("chill", [4, 6, 7]), ("chill vibes", [6, 7]),
             ("party time", [0, 5, 7]), ("party night", [5, 6])]


def _tm(pls):
    rows = [r for r, (_, t) in enumerate(pls) for _ in t]
    cols = [c for _, t in pls for c in t]
    X = sp.csr_matrix((np.ones(len(cols), "float32"), (rows, cols)), shape=(len(pls), N_TRACKS))
    return TrainMatrix(X, [n for n, _ in pls], np.arange(len(pls)), np.zeros(len(pls), int))


def _store():
    ids = [f"t{i}" for i in range(N_TRACKS)]
    rng = np.random.default_rng(0)
    v = rng.normal(size=(N_TRACKS, 4)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return CatalogStore(ids, v, [f"k{i}" for i in range(N_TRACKS)], np.zeros(N_TRACKS, int),
                        ["a", "a", "b", "b", "c", "c", "", ""], {i: n for n, i in enumerate(ids)})


def _train(monkeypatch, pls, store):
    tm = _tm(pls)
    monkeypatch.setattr(title, "load_train_matrix", lambda ids: tm)
    idx = title.TitleIndex(store)
    return lf.Train(tm.X, tm.item_users(), idx)


@pytest.fixture
def store():
    return _store()


@pytest.mark.parametrize("p", range(len(PLAYLISTS)))
@pytest.mark.parametrize("alpha,gamma", [(0.0, 0.0), (0.3, 0.5)])
def test_knn_leave_one_out_equals_deleted_row(monkeypatch, store, p, alpha, gamma):
    full = _train(monkeypatch, PLAYLISTS, store)
    gone = _train(monkeypatch, PLAYLISTS[:p] + PLAYLISTS[p + 1:], store)
    seeds = PLAYLISTS[p][1][:2]
    a = lf.knn_scores(full, seeds, alpha, gamma, drop=p)
    b = lf.knn_scores(gone, seeds, alpha, gamma)
    assert (a is None) == (b is None)
    if a is not None:
        np.testing.assert_allclose(a, b, rtol=1e-6)
    rows = np.arange(N_TRACKS)
    np.testing.assert_array_equal(full.occ_loo(rows, p), gone.occ_loo(rows))


def test_knn_without_drop_matches_cooc(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    monkeypatch.setattr(cooc, "load_train_matrix", lambda ids: _tm(PLAYLISTS))
    cooc._CACHE.clear()
    np.testing.assert_allclose(lf.knn_scores(tr, [0, 1], 0.3, 0.5),
                               cooc.cooc_scores(store, {0, 1}, 0.3, 0.5), rtol=1e-6)


def test_title_exact_group_excludes_own(monkeypatch, store):
    full = _train(monkeypatch, PLAYLISTS, store)
    gone = _train(monkeypatch, PLAYLISTS[1:], store)
    W, exact, n = lf.title_weights(full.idx, "rock", drop=0)
    W2, exact2, n2 = lf.title_weights(gone.idx, "rock")
    assert (exact, n) == (exact2, n2) == (1.0, 2)
    assert W[0, 0] == 0
    np.testing.assert_allclose((W @ full.X).toarray(), (W2 @ gone.X).toarray())


def test_unique_title_falls_back_without_own_playlist(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    p = 6   # "party time" is unique; its track 0 also appears elsewhere, track 7 too
    W, exact, _ = lf.title_weights(tr.idx, "party time", m=20, drop=p)
    assert exact == 0.0 and W[0, p] == 0 and W.nnz > 0
    W_all = lf.title_weights(tr.idx, "party time")[0]
    assert W_all[0, p] == 1   # without drop it is an exact match on itself


@pytest.mark.parametrize("p", [0, 2, 3])
def test_example_features_equal_deleted_row(monkeypatch, store, p):
    full = _train(monkeypatch, PLAYLISTS, store)
    gone = _train(monkeypatch, PLAYLISTS[:p] + PLAYLISTS[p + 1:], store)
    seeds, t = PLAYLISTS[p][1][:1], PLAYLISTS[p][0]
    cent = store.vectors[seeds[0]]
    args = (store, seeds, t, 1, cent, None, [5, 6, 7], None)
    r1, F1, s1 = lf.example_features(full, *args, drop=p)
    r2, F2, s2 = lf.example_features(gone, *args)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_allclose(F1, F2, rtol=1e-6)
    assert not set(r1) & set(seeds)


def test_mode_view_selects_sources_and_columns(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    rows, F, src = lf.example_features(tr, store, [0], "chill", 1, store.vectors[0], store.vectors[1],
                                       [2], [3])
    r, f, _ = lf.mode_view(rows, F, src, "seeds")
    assert f.shape[1] == len(lf.MODE_FEATURES["seeds"])
    assert all(src[np.searchsorted(rows, x)] & lf.MODE_SOURCES["seeds"] for x in r)


@pytest.mark.parametrize("mode", ["seeds", "prompt"])
def test_mode_view_ignores_other_mode_inputs(monkeypatch, store, mode):
    """Training builds all sources at once; serving a single mode passes only its inputs.
    The mode's view (incl. relative features) must match, or train and serve disagree."""
    tr = _train(monkeypatch, PLAYLISTS, store)
    names = lf.FEATURE_SETS[2][mode]
    full = lf.example_features(tr, store, [0], "chill", 1, store.vectors[0], store.vectors[1], [2, 7], [3, 5])
    if mode == "seeds":
        part = lf.example_features(tr, store, [0], None, 1, store.vectors[0], None, [2, 7], None)
    else:
        part = lf.example_features(tr, store, [], "chill", 1, None, store.vectors[1], None, [3, 5])
    r1, f1, _ = lf.mode_view(*full, mode, names)
    r2, f2, _ = lf.mode_view(*part, mode, names)
    if mode == "prompt":   # the seed row is removed from `full` only (the scorer drops it anyway)
        f2, r2 = f2[r2 != 0], r2[r2 != 0]
    np.testing.assert_array_equal(r1, r2)
    if mode == "seeds":
        np.testing.assert_allclose(f1, f2, rtol=1e-6)
    else:   # relative columns differ only through the dropped seed candidate; check the rest
        keep = [i for i, n in enumerate(names) if n not in ("text_rel", "title_rel", "occ_pct")]
        np.testing.assert_allclose(f1[:, keep], f2[:, keep], rtol=1e-6)


def test_add_relative_blocks_match_single_example(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    a = lf.example_features(tr, store, [0], "rock", 1, store.vectors[0], store.vectors[1], [5], [6])[1]
    b = lf.example_features(tr, store, [3], "chill", 1, store.vectors[3], store.vectors[2], [1], [0])[1]
    both = lf.add_relative(np.concatenate([a, b]), np.array([0, len(a)]))
    np.testing.assert_allclose(both[:len(a)], lf.add_relative(a.copy(), np.array([0])))
    np.testing.assert_allclose(both[len(a):], lf.add_relative(b.copy(), np.array([0])))
