"""hidden_ranks vs a brute-force numpy reference on a small random store with duplicate keys and ties."""
import numpy as np
import pytest

from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example
from evaluation.hidden_ranks import hidden_ranks


def make_store(n=40, d=8, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, d)).astype("float32")
    v[7] = v[3]; v[20] = v[3]; v[11] = v[10]            # exact duplicate vectors => score ties
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    keys = [f"k{i}" for i in range(n)]
    keys[15] = keys[5]; keys[30] = keys[5]; keys[7] = "k3"   # duplicate recording keys (3 rows of k5)
    ids = [f"id{i}" for i in range(n)]
    return CatalogStore(ids, v, keys, np.zeros(n, "int64"), [""] * n, {i: r for r, i in enumerate(ids)})


def ex(seed_ids, seed_keys, hidden):
    return Example("e", "t", None, tuple(seed_ids), tuple(seed_keys), frozenset(hidden), {})


def brute(q, e, store):
    s = store.vectors @ q
    bad = {store.row_of[i] for i in e.seed_ids} | {r for r, k in enumerate(store.keys) if k in e.seed_keys}
    live = [r for r in range(len(s)) if r not in bad]
    order = sorted(live, key=lambda r: (-s[r], r))
    out = {}
    for k in e.hidden_keys:
        pos = [i for i, r in enumerate(order) if store.keys[r] == k]
        out[k] = pos[0] + 1 if pos else None
    return out


@pytest.fixture
def case():
    store = make_store()
    exs = [ex(["id1", "id2"], ["k1", "k2"], ["k5", "k3", "k10", "k11", "k39", "absent"]),
           ex([], [], ["k3", "k7", "k5", "k0"]),
           ex(["id3"], ["k3", "k4"], ["k3", "k20", "k5"])]       # hidden key that is also a seed key
    q = np.stack([store.vectors[3], store.vectors[10], np.random.default_rng(5).normal(size=8)]).astype("float32")
    return store, exs, q


def test_matches_bruteforce_numpy(case):
    store, exs, q = case
    got = hidden_ranks(q, exs, store, device="cpu")
    assert got == [brute(q[i], e, store) for i, e in enumerate(exs)]
    assert got[0]["absent"] is None and got[2]["k3"] is None
    assert got[1]["k7"] is None and got[1]["k3"] is not None


def test_ties_lower_row_first(case):
    store, _, _ = case
    # q = vector of rows 3/7/20 (identical): their scores tie; k3 (rows 3,7) ranks 1, row 20 ('k20') ranks 3.
    r = hidden_ranks(store.vectors[3:4], [ex([], [], ["k3", "k20"])], store, device="cpu")[0]
    assert r == {"k3": 1, "k20": 3}


def test_batches(case, monkeypatch):
    import evaluation.hidden_ranks as hr
    store, exs, q = case
    monkeypatch.setattr(hr, "_chunk_size", lambda n, c: 1)
    assert hidden_ranks(q, exs, store, device="cpu") == [brute(q[i], e, store) for i, e in enumerate(exs)]


def test_cuda_matches_when_available(case):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    store, exs, q = case
    assert hidden_ranks(q, exs, store, device="cuda") == hidden_ranks(q, exs, store, device="cpu")
