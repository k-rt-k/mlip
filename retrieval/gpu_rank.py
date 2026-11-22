"""Exact (brute-force) top-k ranking: GPU fp16 index plus a CPU float32 twin.

Both return (scores, rows); rows are int64 with -1 padding where fewer than k
candidates survive `exclude`/`mask` (their scores are -inf).
"""
import numpy as np

CHUNK = 4096                # queries per matmul, as specified
MAX_SCORE_ELEMS = 1 << 28   # cap chunk*N so the score block stays ~1 GB


def _chunk_size(n_rows, chunk):
    return max(1, min(chunk, MAX_SCORE_ELEMS // max(n_rows, 1)))


class NumpyExactIndex:
    """CPU float32 reference; ties go to the lower row (exactly)."""

    def __init__(self, vectors, **_):
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")

    def search(self, queries, k, *, exclude=None, mask=None):
        q = np.asarray(queries, dtype="float32")
        n = len(self.vectors)
        scores = np.full((len(q), k), -np.inf, "float32")
        rows = np.full((len(q), k), -1, np.int64)
        step = _chunk_size(n, CHUNK)
        for lo in range(0, len(q), step):
            s = q[lo:lo + step] @ self.vectors.T
            if mask is not None:
                s[:, ~np.asarray(mask, bool)] = -np.inf
            for i in range(len(s)):
                if exclude is not None and exclude[lo + i]:
                    s[i, list(exclude[lo + i])] = -np.inf
            order = np.argsort(-s, axis=1, kind="stable")[:, :k]  # stable => lower row wins
            top = np.take_along_axis(s, order, 1)
            ok = np.isfinite(top)
            m = order.shape[1]
            scores[lo:lo + len(s), :m] = np.where(ok, top, -np.inf)
            rows[lo:lo + len(s), :m] = np.where(ok, order, -1)
        return scores, rows

    def scores(self, queries, rows):
        rows = np.asarray(rows)
        return np.einsum("qd,qkd->qk", np.asarray(queries, "float32"), self.vectors[rows])


class GpuExactIndex:
    """Vectors resident on the GPU (fp16 by default); scoring in chunks.

    Ties: top-k runs on float32 `score - row*1e-9`, so equal scores prefer the
    lower row. This trades exactness below ~1e-9 (and below float32 resolution
    near the score, ~6e-8) for determinism; fp16 storage adds ~1e-3 error.
    """

    def __init__(self, vectors, *, device="cuda", dtype="float16"):
        import torch
        self._t = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.vectors = torch.as_tensor(np.ascontiguousarray(vectors, "float32")).to(device, self.dtype)
        self._tiebreak = torch.arange(len(vectors), device=device, dtype=torch.float32) * 1e-9

    def search(self, queries, k, *, exclude=None, mask=None):
        t = self._t
        q = np.asarray(queries, dtype="float32")
        n = self.vectors.shape[0]
        kk = min(k, n)
        scores = np.full((len(q), k), -np.inf, "float32")
        rows = np.full((len(q), k), -1, np.int64)
        bad = None if mask is None else ~t.as_tensor(np.asarray(mask, bool), device=self.device)
        step = _chunk_size(n, CHUNK)
        with t.no_grad():
            for lo in range(0, len(q), step):
                qc = t.as_tensor(q[lo:lo + step]).to(self.device, self.dtype)
                s = (qc @ self.vectors.T).float() - self._tiebreak
                if bad is not None:
                    s[:, bad] = -float("inf")
                if exclude is not None:
                    ri, ci = zip(*[(i, c) for i in range(len(qc)) for c in exclude[lo + i]]) \
                        if any(exclude[lo:lo + len(qc)]) else ((), ())
                    if ri:
                        s[t.tensor(ri, device=self.device), t.tensor(ci, device=self.device)] = -float("inf")
                top, idx = t.topk(s, kk, dim=1)
                ok = t.isfinite(top)
                top = top + self._tiebreak[idx]  # undo the tie-break offset
                scores[lo:lo + len(qc), :kk] = t.where(ok, top, -float("inf")).cpu().numpy()
                rows[lo:lo + len(qc), :kk] = t.where(ok, idx, -1).cpu().numpy()
        return scores, rows

    def scores(self, queries, rows):
        t = self._t
        qc = t.as_tensor(np.asarray(queries, "float32")).to(self.device, self.dtype)
        r = t.as_tensor(np.asarray(rows, np.int64), device=self.device)
        with t.no_grad():
            return t.einsum("qd,qkd->qk", qc, self.vectors[r]).float().cpu().numpy()
