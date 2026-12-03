"""Pure helpers of the drift analyses (Q5 embedding drift, Q6 mood-name drift) and the figure helpers."""
from datetime import datetime, timezone

import numpy as np
import pytest
import scipy.sparse as sp

from experiments.temporal import common
from experiments.temporal.embedding_drift import nn_cosine, probe_auc, spread
from experiments.temporal.name_drift import LAST, YEARS, audio_drift, load_terms, playlist_vectors, year_bins


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_year_bins_folds_early_years_into_first_bin():
    ts = [int(datetime(y, 6, 1, tzinfo=timezone.utc).timestamp()) for y in (2010, 2013, 2015, 2017)]
    assert year_bins(ts).tolist() == [2013, 2013, 2015, 2017]


def test_playlist_vectors_is_unit_count_weighted_mean():
    X = sp.csr_matrix(np.array([[2, 0, 1], [0, 1, 0]], dtype=np.float32))
    V = np.eye(3, dtype=np.float32)
    got = playlist_vectors(X, np.array([0, 1]), V)
    np.testing.assert_allclose(got[0], _unit(np.array([2, 0, 1.0])), rtol=1e-6)
    np.testing.assert_allclose(got[1], [0, 1, 0])


def test_audio_drift_near_zero_without_drift_and_positive_with_it():
    rng = np.random.default_rng(0)
    d, n = 16, 400
    direction = _unit(rng.normal(size=d))
    bg = {y: np.zeros(d) for y in YEARS}
    same = {y: direction + 0.5 * rng.normal(size=(n, d)) for y in YEARS}
    stable = audio_drift(same, bg, {y: n for y in YEARS}, np.random.default_rng(1))
    assert all(abs(s["mean"]) < 0.02 for s in stable.values())
    other = _unit(rng.normal(size=d))
    moved = {**same, YEARS[0]: other + 0.5 * rng.normal(size=(n, d))}
    out = audio_drift(moved, bg, {y: n for y in YEARS}, np.random.default_rng(1))
    assert out[YEARS[0]]["lo"] > 0.3 and LAST not in out


def test_audio_drift_skips_small_years():
    rng = np.random.default_rng(0)
    vecs = {y: rng.normal(size=(100, 4)) for y in YEARS}
    out = audio_drift(vecs, {y: np.zeros(4) for y in YEARS}, {**{y: 100 for y in YEARS}, 2014: 10},
                      np.random.default_rng(0))
    assert 2014 not in out and 2013 in out


def test_load_terms_keeps_kind_and_excludes_popularity_words():
    terms = load_terms()
    assert terms["chill"] == "mood" and terms["workout"] == "activity" and terms["summer"] == "time_relative"
    assert not {"popular", "hits", "top"} & set(terms)


def test_nn_cosine_ignores_near_duplicates():
    import faiss
    base = _unit(np.array([[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1]], dtype=np.float32))
    index = faiss.IndexFlatIP(3)
    index.add(base)
    q = base[:1]                       # itself (cos 1) is skipped; next best is row 1 (cos 0.8)
    assert nn_cosine(index, q)[0] == pytest.approx(0.8, abs=1e-6)


def test_probe_auc_chance_vs_separable():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(300, 8)), rng.normal(size=(300, 8))
    assert abs(probe_auc(a, b)["mean"] - 0.5) < 0.1
    assert probe_auc(a + 3, b)["mean"] > 0.95


def test_spread_of_identical_vectors_is_one():
    v = np.tile(_unit(np.array([1.0, 2.0])), (10, 1))
    assert spread(v) == pytest.approx(1.0)


def test_figure_helpers_write_pngs(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "FIGS", tmp_path)
    common.heatmap_figure("h", [[0.1, np.nan], [0.3, 0.0]], ["a", "b"], ["x", "y"], "t", "l")
    common.dot_figure("d", {"a": {"mean": 1, "lo": 0.5, "hi": 2}, "b": {"mean": -1, "lo": -2, "hi": 0.5}}, "t", "x")
    common.grouped_bars("g", {"s": {"x": {"mean": 3}}, "t": {"x": {"mean": 1, "lo": 0.5, "hi": 2}}}, ["x"], "t", "y",
                        counts=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.png", "g.png", "h.png"]
