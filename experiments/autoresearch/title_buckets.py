"""Deterministic title hash buckets (0-9): hold titles out of training without reading split files."""
import hashlib

from experiments.autoresearch.methods.title import normalize

HELDOUT = frozenset({0, 1})   # evaluation titles
RERANK = frozenset({2, 3})    # reranker-training titles


def bucket(title: str) -> int:
    """Bucket of the normalised title, so titles that normalise equal share a bucket."""
    return int(hashlib.sha256(normalize(title).encode()).hexdigest()[:8], 16) % 10


def in_buckets(title: str, buckets) -> bool:
    return bucket(title) in buckets


def parse_buckets(s: str) -> frozenset:
    """Parse CLI strings like "0,1,2,3"; empty -> empty set; values outside 0..9 raise ValueError."""
    out = frozenset(int(x) for x in s.split(",") if x.strip())
    if any(not 0 <= b <= 9 for b in out):
        raise ValueError(f"buckets must be in 0..9: {s!r}")
    return out
