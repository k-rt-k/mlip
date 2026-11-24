"""Title bucket determinism and adapter title exclusion on a toy train matrix."""
import numpy as np
import pytest
import scipy.sparse as sp

from evaluation.train_matrix import TrainMatrix
from experiments.autoresearch import title_buckets as tb
from experiments.autoresearch.train_adapter import title_pairs


def test_bucket_deterministic_and_normalised():
    assert tb.bucket("Rock!") == tb.bucket("rock") == tb.bucket("  ROCK ")
    assert 0 <= tb.bucket("rock") < 10


def test_bucket_distribution():
    counts = np.bincount([tb.bucket(f"playlist title {i}") for i in range(2000)], minlength=10) / 2000
    assert ((counts > 0.05) & (counts < 0.15)).all()


def test_parse_buckets():
    assert tb.parse_buckets("") == frozenset()
    assert tb.parse_buckets("0,1, 3") == frozenset({0, 1, 3})
    for bad in ("10", "-1", "a"):
        with pytest.raises(ValueError):
            tb.parse_buckets(bad)


def test_in_buckets_and_constants():
    t = "rock"
    assert tb.in_buckets(t, {tb.bucket(t)}) and not tb.in_buckets(t, set())
    assert tb.HELDOUT == {0, 1} and tb.RERANK == {2, 3}


def _tm(n=60, n_tracks=6):
    titles = [f"title {i}" for i in range(n)]
    X = sp.csr_matrix(np.tile(np.eye(n_tracks, dtype="float32"), (n // n_tracks, 1)))
    return TrainMatrix(X, titles, np.arange(n), np.zeros(n, int))


def test_title_pairs_exclusion():
    tm, vec = _tm(), np.random.default_rng(0).normal(size=(6, 4)).astype("float32")
    ex = frozenset({0, 1, 2})
    base = title_pairs(tm, vec, 1000, 0)
    assert any(tb.in_buckets(t, ex) for t in base[0])
    titles, Y, counts = title_pairs(tm, vec, 1000, 0, exclude=ex)
    assert titles and not any(tb.in_buckets(t, ex) for t in titles)
    assert len(Y) == len(counts) == len(titles)


def test_title_pairs_empty_exclude_identical():
    tm, vec = _tm(), np.random.default_rng(0).normal(size=(6, 4)).astype("float32")
    a, b = title_pairs(tm, vec, 30, 3), title_pairs(tm, vec, 30, 3, exclude=frozenset())
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
