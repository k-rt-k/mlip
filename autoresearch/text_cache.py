"""CLAP text embeddings with a per-text on-disk cache (only misses hit the model)."""
import hashlib
from pathlib import Path

import numpy as np

from autoresearch.paths import data_path
from spotify.src.embeddings import Clap

CLAP_REVISION = "195c3a3e68faebb3e2088b9a79e79b43ddbda76b"
BATCH = 256
DIM = 512


class TextEncoder:
    def __init__(self, revision=CLAP_REVISION, device=None, cache_dir=None):
        self.revision, self.device = revision, device
        self.cache_dir = Path(cache_dir or data_path("cache", "clap-text"))
        self._clap = None  # loaded lazily so all-hit runs never touch the model

    def _path(self, text):
        key = hashlib.sha256(f"{self.revision}\0{text}".encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.npy"

    def encode(self, texts):
        """(N, 512) normalised embeddings, in input order."""
        out = np.zeros((len(texts), DIM), "float32")
        misses = {}  # text -> positions, deduplicated
        for i, t in enumerate(texts):
            p = self._path(t)
            if p.exists():
                out[i] = np.load(p)
            else:
                misses.setdefault(t, []).append(i)
        todo = list(misses)
        for lo in range(0, len(todo), BATCH):
            batch = todo[lo:lo + BATCH]
            if self._clap is None:
                self._clap = Clap(self.device, revision=self.revision)
            vecs = np.asarray(self._clap.embed_text(batch), "float32")
            for t, v in zip(batch, vecs):
                p = self._path(t)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, v)
                out[misses[t]] = v
        return out
