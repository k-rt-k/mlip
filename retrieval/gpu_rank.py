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
    """Vectors resident on the GPU (float32 by default); scoring in chunks.

    Scores are float32. Ties are resolved exactly like NumpyExactIndex: topk
    finds the k-th score, every candidate scoring >= it is gathered (boundary
    ties may exceed k), then sorted by (-score, row) and cut to k. So equal
    float32 scores always return the lower row first, and reruns are
    bit-identical. dtype="float16" stores vectors in fp16 (half the memory,
    ~1e-3 score error; ties are then those of the fp16 matmul output).
    """

    def __init__(self, vectors, *, device="cuda", dtype="float32"):
        import torch
        self._t = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.vectors = torch.as_tensor(np.ascontiguousarray(vectors, "float32")).to(device, self.dtype)

    def search(self, queries, k, *, exclude=None, mask=None):
        """TF32 matmuls are disabled for the call (exact float32 scores), then the flag is restored."""
        mm = self._t.backends.cuda.matmul
        prev, mm.allow_tf32 = mm.allow_tf32, False
        try:
            return self._search(queries, k, exclude=exclude, mask=mask)
        finally:
            mm.allow_tf32 = prev

    def _search(self, queries, k, *, exclude=None, mask=None):
        t = self._t
        inf = float("inf")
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
                s = (qc @ self.vectors.T).float()
                if bad is not None:
                    s[:, bad] = -inf
                if exclude is not None:
                    pairs = [(i, c) for i in range(len(qc)) for c in exclude[lo + i]]
                    if pairs:
                        ri, ci = zip(*pairs)
                        s[t.tensor(ri, device=self.device), t.tensor(ci, device=self.device)] = -inf
                thr = t.topk(s, kk, dim=1).values[:, -1:]
                qi, ri = t.nonzero((s >= thr) & t.isfinite(s), as_tuple=True)
                sv = s[qi, ri].cpu().numpy()
                qi, ri = qi.cpu().numpy(), ri.cpu().numpy()
                order = np.lexsort((ri, -sv, qi))  # by query, -score, row
                qi, ri, sv = qi[order], ri[order], sv[order]
                first = np.searchsorted(qi, np.arange(len(qc)))
                pos = np.arange(len(qi)) - first[qi]
                keep = pos < k
                scores[lo + qi[keep], pos[keep]] = sv[keep]
                rows[lo + qi[keep], pos[keep]] = ri[keep]
        return scores, rows

    def scores(self, queries, rows):
        t = self._t
        qc = t.as_tensor(np.asarray(queries, "float32")).to(self.device, self.dtype)
        r = t.as_tensor(np.asarray(rows, np.int64), device=self.device)
        with t.no_grad():
            return t.einsum("qd,qkd->qk", qc, self.vectors[r]).float().cpu().numpy()
