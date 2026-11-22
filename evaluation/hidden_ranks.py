"""Exact rank of each hidden recording among the catalog rows a method may return.

Same candidate set and tie-break as `retrieval.gpu_rank` (seed rows/keys excluded, lower row wins
ties), scored in exact fp32 (GPU torch when available, numpy otherwise; TF32 off).
"""
import numpy as np

from retrieval.gpu_rank import _chunk_size


def _backend(device):
    """(torch module | None, device); numpy for device 'cpu' or when CUDA is missing."""
    if device == "cpu":
        return None, "cpu"
    try:
        import torch
    except ImportError:
        return None, "cpu"
    if device is None:
        device = "cuda" if torch.cuda.is_available() else None
    return (torch, device) if device else (None, "cpu")


def _excluded(ex, store, rows_of):
    rows = {store.row_of[i] for i in ex.seed_ids if i in store.row_of}
    for k in ex.seed_keys:
        rows.update(rows_of.get(k, ()))
    return sorted(rows)


def _rank_of_key(s, rows, drop):
    """1-based rank of the best row in `rows` (minus `drop`) within score row `s`; None if none left."""
    rows = [r for r in rows if r not in drop]
    if not rows:
        return None
    vals = np.asarray(s[rows].cpu() if hasattr(s, "cpu") else s[rows])
    best = rows[int(np.argmax(vals))]          # argmax takes the first max; rows ascend => lower row
    sv = s[best]
    return int((s > sv).sum()) + int((s[:best] == sv).sum()) + 1


def hidden_ranks(queries, examples, store, *, device=None):
    """Per example {hidden_key: rank | None}; None = no eligible catalog row has that key."""
    q = np.asarray(queries, dtype="float32")
    assert len(q) == len(examples)
    rows_of: dict[str, list[int]] = {}
    for r, k in enumerate(store.keys):
        rows_of.setdefault(k, []).append(r)
    torch, dev = _backend(device)
    if torch is None:
        mat = np.ascontiguousarray(store.vectors, dtype="float32")
    else:
        mat = torch.as_tensor(np.ascontiguousarray(store.vectors, "float32")).to(dev)
    mm = torch.backends.cuda.matmul if torch is not None else None
    prev = None if mm is None else mm.allow_tf32
    if mm is not None:
        mm.allow_tf32 = False
    out = []
    try:
        step = _chunk_size(len(store.keys), 256)
        for lo in range(0, len(q), step):
            qc = q[lo:lo + step]
            if torch is None:
                scores = qc @ mat.T
            else:
                with torch.no_grad():
                    scores = torch.as_tensor(qc).to(dev) @ mat.T
            for i, ex in enumerate(examples[lo:lo + step]):
                drop = _excluded(ex, store, rows_of)
                s = scores[i]
                if drop:
                    s[drop] = -np.inf
                dset = set(drop)
                out.append({k: _rank_of_key(s, rows_of.get(k, []), dset) for k in sorted(ex.hidden_keys)})
    finally:
        if mm is not None:
            mm.allow_tf32 = prev
    return out
