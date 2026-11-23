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
    """Key-level rank by the scorer's own order: position in scoring.ranked_keys over all (-score, row) rows."""
    from evaluation.scoring import ranked_keys
    s = store.vectors @ q
    order = sorted(range(len(s)), key=lambda r: (-s[r], r))
    keys = ranked_keys(order, store, e)
    return {k: keys.index(k) + 1 if k in keys else None for k in e.hidden_keys}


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


def test_rank_le_k_agrees_with_scorer_hit_at_k(case):
    from evaluation.scoring import ranked_keys
    store, exs, q = case
    got = hidden_ranks(q, exs, store, device="cpu")
    for i, e in enumerate(exs):
        order = [int(r) for r in np.argsort(-(store.vectors @ q[i]), kind="stable")]
        for k in (1, 3, 5, 10, 30):
            top = set(ranked_keys(order, store, e, k))
            assert {h for h, r in got[i].items() if r is not None and r <= k} == top & e.hidden_keys


def test_duplicate_keys_above_hidden_count_once(case):
    store, _, _ = case
    # q = row 5's vector: rows 5/15/30 share key k5 and rank at top by row; k3 must not be pushed down by them.
    r = hidden_ranks(store.vectors[5:6], [ex([], [], ["k5", "k6"])], store, device="cpu")[0]
    assert r == brute(store.vectors[5], ex([], [], ["k5", "k6"]), store) and r["k5"] == 1


def test_ties_lower_row_first(case):
    store, _, _ = case
    # rows 3/7/20 tie; rows 3,7 share key k3 (counted once) so k3 ranks 1 and k20 ranks 2.
    r = hidden_ranks(store.vectors[3:4], [ex([], [], ["k3", "k20"])], store, device="cpu")[0]
    assert r == {"k3": 1, "k20": 2}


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
