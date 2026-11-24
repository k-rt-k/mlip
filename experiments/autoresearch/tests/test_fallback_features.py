"""Fallback reranker candidates and features on a toy train matrix.

Core property: features for playlist p with drop=p (and leave-one-out occ in the candidate stage)
equal features computed on the matrix with row p deleted.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from evaluation.catalog_store import CatalogStore
from evaluation.train_matrix import TrainMatrix
from experiments.autoresearch import title_buckets as tb
from experiments.autoresearch import train_ltr
from experiments.autoresearch.methods import fallback_features as ff, ltr_features as lf, pop, title

N_TRACKS = 8
PLAYLISTS = [("rock", [0, 1, 2, 3]), ("Rock!", [0, 1, 4]), ("rock", [1, 2, 5]),
             ("chill", [3, 4, 6]), ("chill", [4, 6, 7]), ("chill vibes", [6, 7]),
             ("party time", [0, 5, 7]), ("party night", [5, 6])]
ARTISTS = ["a", "a", "b", "b", "c", "c", "", ""]


def _tm(pls):
    rows = [r for r, (_, t) in enumerate(pls) for _ in t]
    cols = [c for _, t in pls for c in t]
    X = sp.csr_matrix((np.ones(len(cols), "float32"), (rows, cols)), shape=(len(pls), N_TRACKS))
    return TrainMatrix(X, [n for n, _ in pls], np.arange(len(pls)), np.zeros(len(pls), int))


@pytest.fixture
def store():
    ids = [f"t{i}" for i in range(N_TRACKS)]
    rng = np.random.default_rng(0)
    v = rng.normal(size=(N_TRACKS, 4)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    occ = np.array([3, 5, 2, 2, 3, 3, 4, 3])   # differs from X counts on purpose (row 1)
    return CatalogStore(ids, v, [f"k{i}" for i in range(N_TRACKS)], occ, ARTISTS,
                        {i: n for n, i in enumerate(ids)})


def _train(monkeypatch, pls, store):
    tm = _tm(pls)
    monkeypatch.setattr(title, "load_train_matrix", lambda ids: tm)
    return lf.Train(tm.X, tm.item_users(), title.TitleIndex(store))


def _search(store, q):
    """Exact search over the toy catalog, best first (ties: lower row), as the ranker returns."""
    s = store.vectors @ q
    order = np.lexsort((np.arange(len(s)), -s))
    return s[order].astype("float32"), order.astype(np.int64)


def test_candidates_match_pop_rerank(store):
    sims, rows = _search(store, store.vectors[2])
    full_rows, full_score = pop._rerank(sims.astype("float64"), rows, store, 8.0)
    for cand in (3, 8):
        r, base, z, sim, a_rank = ff.candidates(sims, rows, store.occurrences, beta=8.0, cand=cand)
        np.testing.assert_array_equal(r, full_rows[:cand])
        np.testing.assert_allclose(base, full_score[:cand])
        where = {int(x): i for i, x in enumerate(rows)}
        np.testing.assert_allclose(sim, [sims[where[int(x)]] for x in r])
        np.testing.assert_allclose(z, (sim - sims.mean()) / sims.std(), rtol=1e-6)
        np.testing.assert_array_equal(a_rank, [where[int(x)] for x in r])   # rows came sorted by sim


def test_candidates_ties_to_lower_row(store):
    sims = np.zeros(4, "float32")
    occ = np.zeros(N_TRACKS)
    r, *_ = ff.candidates(sims, np.array([5, 3, 7, 1]), occ, cand=4)
    np.testing.assert_array_equal(r, [1, 3, 5, 7])


def _pipeline(tr, store, q, text, drop, cand=5, **kw):
    sims, rows = _search(store, q)
    occ = ff.occ_vector(tr, drop)
    r, base, z, sim, a_rank = ff.candidates(sims, rows, occ, beta=8.0, cand=cand)
    F = ff.features(tr, store, text, r, z, sim, a_rank, beta=8.0, drop=drop, **kw)
    return r, base, F


@pytest.mark.parametrize("p", range(len(PLAYLISTS)))
@pytest.mark.parametrize("cand,kw", [(5, {}), (8, {"artist_top": 3, "coh_top": 4})])
def test_features_leave_one_out_equals_deleted_row(monkeypatch, store, p, cand, kw):
    full = _train(monkeypatch, PLAYLISTS, store)
    ff._CACHE.clear()
    gone = _train(monkeypatch, PLAYLISTS[:p] + PLAYLISTS[p + 1:], store)
    q, text = store.vectors[p % N_TRACKS], store.vectors[(p + 3) % N_TRACKS]
    r1, b1, F1 = _pipeline(full, store, q, text, p, cand, **kw)
    r2, b2, F2 = _pipeline(gone, store, q, text, None, cand, **kw)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_allclose(F1, F2, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(F1[:, ff.FEATURES.index("base")], b1, rtol=1e-6)


def _col(F, name):
    return F[:, ff.FEATURES.index(name)]


def test_coherence_hand_example(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    rows = np.array([0, 1, 2])
    z = np.array([1.0, 0.0, -1.0])   # base order 0, 1, 2; all three are in the top-20
    F = ff.features(tr, store, store.vectors[0], rows, z, np.array([0.9, 0.5, 0.1]), np.arange(3))
    # occ: t0=3, t1=3, t2=2; C01=2, C02=1, C12=2 (playlists 0,1 / 0 / 0,2)
    c01, c02, c12 = 2 / 3, 1 / np.sqrt(6), 2 / np.sqrt(6)
    np.testing.assert_allclose(_col(F, "coh"), [(c01 + c02) / 2, (c01 + c12) / 2, (c02 + c12) / 2],
                               rtol=1e-6)
    np.testing.assert_allclose(_col(F, "coh_rel"), _col(F, "coh") / _col(F, "coh").max(), rtol=1e-6)
    # drop playlist 0: occ t0=2, t1=2, t2=1; C01=1, C02=0, C12=1
    G = ff.features(tr, store, store.vectors[0], rows, z, np.array([0.9, 0.5, 0.1]), np.arange(3), drop=0)
    d01, d12 = 1 / 2, 1 / np.sqrt(2)
    np.testing.assert_allclose(_col(G, "coh"), [d01 / 2, (d01 + d12) / 2, d12 / 2], rtol=1e-6)


def test_coherence_zero_without_cooccurrence(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    F = ff.features(tr, store, store.vectors[0], np.array([2, 7]), np.zeros(2), np.ones(2), np.arange(2))
    np.testing.assert_array_equal(_col(F, "coh"), [0, 0])
    np.testing.assert_array_equal(_col(F, "coh_rel"), [0, 0])


def test_artist_features_hand_check(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    rows = np.array([0, 1, 2, 4, 6, 7])
    z = np.array([50.0, 40, 30, 20, 10, 0])   # z dominates: base order = row order
    args = (tr, store, store.vectors[0], rows, z, np.linspace(1, 0.5, 6), np.arange(6))
    F = ff.features(*args, artist_top=3)
    # X occ: a = t0+t1 = 6, b = t2+t3 = 4, c = t4+t5 = 6, "" -> 0
    np.testing.assert_allclose(_col(F, "artist_log_occ"), np.log1p([6, 6, 4, 6, 0, 0]))
    # top-3 by base are rows 0, 1, 2 (artists a, a, b)
    np.testing.assert_array_equal(_col(F, "artist_n_top"), [2, 2, 1, 0, 0, 0])
    G = ff.features(*args, artist_top=3, drop=0)   # playlist 0 holds t0..t3
    np.testing.assert_allclose(_col(G, "artist_log_occ"), np.log1p([4, 4, 2, 6, 0, 0]))


def test_simple_columns(monkeypatch, store):
    tr = _train(monkeypatch, PLAYLISTS, store)
    sims, rows = _search(store, store.vectors[1])
    r, base, z, sim, a_rank = ff.candidates(sims, rows, ff.occ_vector(tr), cand=6)
    text = store.vectors[4]
    F = ff.features(tr, store, text, r, z, sim, a_rank)
    assert F.shape == (6, len(ff.FEATURES)) and F.dtype == np.float32
    np.testing.assert_allclose(_col(F, "a_sim"), sim, rtol=1e-6)
    np.testing.assert_array_equal(_col(F, "a_rank"), a_rank)
    np.testing.assert_allclose(_col(F, "a_z"), z, rtol=1e-6)
    np.testing.assert_allclose(_col(F, "c_sim"), store.vectors[r] @ text, rtol=1e-6)
    np.testing.assert_allclose(_col(F, "log_occ"), np.log1p(tr.occ[r]))
    np.testing.assert_allclose(_col(F, "base"), base, rtol=1e-6)
    np.testing.assert_array_equal(_col(F, "base_rank"), np.arange(6))   # candidates come in base order
    np.testing.assert_allclose(_col(F, "a_sim_rel"), sim / sim.max(), rtol=1e-6)
    pct, occ = _col(F, "occ_pct"), tr.occ[r]
    assert ((pct > 0) & (pct < 1)).all()
    assert all(pct[i] > pct[j] for i in range(6) for j in range(6) if occ[i] > occ[j])


def test_feature_sets_are_column_subsets():
    sets = ff.FEATURE_SETS
    assert sets["v1"] == ff.FEATURES
    assert set(sets["no_coh"]) == set(ff.FEATURES) - {"coh", "coh_rel"}
    assert set(sets["no_adapter"]) == set(ff.FEATURES) - {"a_sim", "a_rank", "a_z", "a_sim_rel"}
    assert set(sets["no_artist"]) == set(ff.FEATURES) - {"artist_log_occ", "artist_n_top"}
    for names in sets.values():   # order follows FEATURES
        assert names == [f for f in ff.FEATURES if f in names]


def _fake_tr(titles, lens):
    X = sp.csr_matrix(np.array([[1] * n + [0] * (40 - n) for n in lens], dtype="float32"))
    return SimpleNamespace(X=X, idx=SimpleNamespace(tm=SimpleNamespace(titles=titles)))


def test_eligible_rows_title_bucket_filter():
    titles = [f"playlist {i}" for i in range(40)] + ["", "x"]
    tr = _fake_tr(titles, [30] * 40 + [30, 10])
    base = train_ltr.eligible_rows(tr, 30, "first")
    np.testing.assert_array_equal(base, train_ltr.eligible_rows(tr, 30, "first", title_buckets=None))
    keep = train_ltr.eligible_rows(tr, 30, "first", title_buckets=tb.RERANK)
    assert len(keep) and set(keep) < set(base)
    assert all(tb.bucket(titles[r]) in tb.RERANK for r in keep)
    assert {r for r in base if tb.bucket(titles[r]) in tb.RERANK} == set(keep)


def test_eligible_rows_int64_and_empty_raises():
    titles = [f"playlist {i}" for i in range(5)]
    tr = _fake_tr(titles, [30] * 5)
    assert train_ltr.eligible_rows(tr, 30, "first").dtype == np.int64
    with pytest.raises(ValueError, match="no eligible"):
        train_ltr.eligible_rows(tr, 30, "first", title_buckets=frozenset())


def test_group_playlists_and_example_index():
    from experiments.autoresearch import train_fallback_rerank as tfr
    exs = [(4, 5, [], "a", frozenset()), (4, 20, [], "a", frozenset()), (9, 5, [], "b", frozenset())]
    pls = tfr.group_playlists(exs)
    assert [(r, t, e) for r, t, e in pls] == [(4, "a", [0, 1]), (9, "b", [2])]
    d = {"pl_start": np.array([0, 3, 5]), "ex_pl": np.array([0, 0, 1])}
    idx, group = tfr.example_index(d)
    np.testing.assert_array_equal(idx, [0, 1, 2, 0, 1, 2, 3, 4])
    np.testing.assert_array_equal(group, [0, 0, 0, 1, 1, 1, 2, 2])


def test_fit_learns_signal_and_reports_stats():
    from experiments.autoresearch import train_fallback_rerank as tfr
    rng = np.random.default_rng(0)
    n_pl, c = 40, 30
    F = rng.normal(size=(n_pl * c, len(ff.FEATURES))).astype("float32")
    sig = F[:, ff.FEATURES.index("coh")]
    y_pl = sig > 1.0                      # label depends on coh only; base is noise
    d = {"F": F, "pl_start": np.arange(n_pl + 1) * c, "ex_pl": np.arange(n_pl),
         "y": y_pl, "keep": np.ones(n_pl * c, bool), "recall": np.full(n_pl, 0.5),
         "key": np.arange(n_pl * c),
         "ex_bucket": np.full(n_pl, 2)}
    mcfg = {"iters": 20, "lr": 0.1, "leaves": 7, "min_leaf": 5, "l2": 0.0, "neg_frac": 1.0, "seed": 0,
            "fset": "v1"}
    titles = np.array([f"t{i}" for i in range(n_pl)], dtype=object)
    _, st = tfr.fit(d, mcfg, titles, val_frac=0.25)
    assert st["val_examples"] == 10 and st["n_val_titles"] == 10 and st["heldout_title_leaks"] == 0 and st["cand_recall"] == 0.5
    assert st["val_p5"] > st["val_p5_base"]
    d["ex_bucket"][0] = 1
    assert tfr.fit(d, mcfg, titles, val_frac=0.25)[1]["heldout_title_leaks"] == 1


def test_serving_path_uses_matrix_counts(monkeypatch, store):
    """Serving: candidates(..., occ_vector(tr)) + features(drop=None) -> base equals the candidate
    score and candidates arrive in base order (store.occurrences is not used)."""
    tr = _train(monkeypatch, PLAYLISTS, store)
    sims, rows = _search(store, store.vectors[5])
    r, base, z, sim, a_rank = ff.candidates(sims, rows, ff.occ_vector(tr), cand=6)
    F = ff.features(tr, store, store.vectors[5], r, z, sim, a_rank, drop=None)
    np.testing.assert_allclose(_col(F, "base"), base, rtol=1e-6)
    np.testing.assert_array_equal(_col(F, "base_rank"), np.arange(6))
    np.testing.assert_array_equal(ff.occ_vector(tr), tr.occ)


def test_first_per_key_keeps_best_scored_duplicate():
    from experiments.autoresearch import train_fallback_rerank as tfr
    score = np.array([0.1, 0.9, 0.5, 0.8, 0.7])
    key = np.array([7, 7, 3, 3, 7])
    group = np.array([0, 0, 0, 1, 1])
    np.testing.assert_array_equal(tfr.first_per_key(score, key, group), [False, True, True, True, True])
    y = np.array([True, True, False, True, True])   # duplicate hit counts once
    m = tfr.first_per_key(score, key, group)
    assert train_ltr.precision_at5(score[m], y[m], group[m]) == pytest.approx((1 / 5 + 2 / 5) / 2)


@pytest.mark.parametrize("excl,allow,ok", [([0, 1, 2, 3], False, True), ([2, 3], False, True),
                                           ([0, 1], False, False), ([], True, True)])
def test_adapter_overlap(excl, allow, ok):
    from experiments.autoresearch import train_fallback_rerank as tfr
    meta = {"config": {"exclude_buckets": excl} if excl else {}}
    if not ok:
        with pytest.raises(SystemExit):
            tfr.adapter_overlap(meta, {2, 3}, allow)
        return
    st = tfr.adapter_overlap(meta, {2, 3}, allow)
    assert st["adapter_excludes_train_buckets"] == ({2, 3} <= set(excl))
    assert st["adapter_excludes_heldout"] == ({0, 1} <= set(excl))


def test_title_split_never_shares_a_title():
    from experiments.autoresearch import train_fallback_rerank as tfr
    titles = np.array([f"t{i % 23}" for i in range(200)], dtype=object)
    val = tfr.title_split(titles, 0.1, seed=0)
    assert not set(titles[val]) & set(titles[~val])
    assert len(set(titles[val])) == 2   # round(23 * 0.1)
    np.testing.assert_array_equal(val, tfr.title_split(titles, 0.1, seed=0))
    assert len(set(titles[tfr.title_split(titles, 0.01, seed=0)])) == 1   # at least one title


def test_cap_per_title():
    titles = ["Rock", "rock!", "ROCK", "chill", "chill", "party", "rock"]
    rows = np.arange(len(titles))
    keep = train_ltr.cap_per_title(rows, titles, 2, seed=0)
    norm = [title.normalize(titles[r]) for r in keep]
    assert norm.count("rock") == 2 and norm.count("chill") == 2 and norm.count("party") == 1
    assert list(keep) == sorted(keep)
    np.testing.assert_array_equal(keep, train_ltr.cap_per_title(rows, titles, 2, seed=0))
    assert len(train_ltr.cap_per_title(rows, titles, 1, seed=0)) == 3
