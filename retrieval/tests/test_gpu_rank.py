import numpy as np
import pytest

from retrieval.gpu_rank import GpuExactIndex, NumpyExactIndex


def unit(n, d=16, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_numpy_matches_bruteforce():
    v, q = unit(1000), unit(20, seed=1)
    _, rows = NumpyExactIndex(v).search(q, 10)
    expect = np.argsort(-(q @ v.T), axis=1)[:, :10]
    assert (rows == expect).all()


def test_exclude_and_mask():
    v, q = unit(200), unit(3, seed=2)
    idx = NumpyExactIndex(v)
    _, base = idx.search(q, 5)
    _, rows = idx.search(q, 5, exclude=[{int(base[0, 0])}, set(), set()])
    assert base[0, 0] not in rows[0] and (rows[1:] == base[1:]).all()
    mask = np.zeros(200, bool)
    mask[:4] = True
    scores, rows = idx.search(q, 6, mask=mask)
    assert set(rows[0, :4]) == {0, 1, 2, 3} and (rows[:, 4:] == -1).all()
    assert rows.dtype == np.int64
    assert np.isneginf(scores[:, 4:]).all()


def test_tie_break_lower_row():
    v = np.tile(unit(1, seed=3), (50, 1))
    _, rows = NumpyExactIndex(v).search(unit(2, seed=4), 5)
    assert (rows == np.arange(5)).all()


def test_scores():
    v, q = unit(30), unit(2, seed=5)
    rows = np.array([[1, 2], [3, 4]])
    out = NumpyExactIndex(v).scores(q, rows)
    assert np.allclose(out[1], q[1] @ v[[3, 4]].T)


def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


def test_gpu_float32_matches_numpy():
    _cuda()
    v, q = unit(5000, 64), unit(50, 64, seed=6)
    ex = [{int(i)} for i in range(50)]
    mask = np.arange(5000) % 3 != 0
    gs, gr = GpuExactIndex(v).search(q, 10, exclude=ex, mask=mask)
    ns, nr = NumpyExactIndex(v).search(q, 10, exclude=ex, mask=mask)
    assert (gr == nr).all() and np.abs(gs - ns).max() < 1e-5
    assert np.abs(GpuExactIndex(v).scores(q, nr) - NumpyExactIndex(v).scores(q, nr)).max() < 1e-5


def test_gpu_float16_close_to_numpy():
    _cuda()
    v, q = unit(5000, 64), unit(50, 64, seed=6)
    gs, gr = GpuExactIndex(v, dtype="float16").search(q, 10)
    ns, nr = NumpyExactIndex(v).search(q, 10)
    assert np.abs(gs - ns).max() < 1e-3 and (gr == nr).mean() > 0.95


def test_gpu_ties_ascending_and_match_numpy():
    _cuda()
    v = np.tile(unit(1, 64, seed=3), (5000, 1))
    q = unit(3, 64, seed=4)
    _, gr = GpuExactIndex(v).search(q, 10)
    _, nr = NumpyExactIndex(v).search(q, 10)
    assert (gr == np.arange(10)).all() and (gr == nr).all()


def test_gpu_rerun_identical():
    _cuda()
    v, q = unit(5000, 64), unit(50, 64, seed=6)
    idx = GpuExactIndex(v)
    s1, r1 = idx.search(q, 10)
    s2, r2 = idx.search(q, 10)
    assert (r1 == r2).all() and (s1 == s2).all()


def test_gpu_search_disables_tf32_and_restores_flag(monkeypatch):
    _cuda()
    import torch
    from retrieval.gpu_rank import GpuExactIndex
    seen, real_topk = [], torch.topk
    monkeypatch.setattr(torch, "topk", lambda *a, **k: (seen.append(torch.backends.cuda.matmul.allow_tf32),
                                                        real_topk(*a, **k))[1])
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        v = np.random.default_rng(0).normal(size=(50, 8)).astype("float32")
        GpuExactIndex(v).search(v[:3], 5)
        assert seen and not any(seen)
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
