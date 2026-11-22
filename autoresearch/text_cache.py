"""CLAP text embeddings with a per-text on-disk cache (only misses hit the model)."""
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from autoresearch.paths import data_path
from spotify.src.embeddings import Clap

CLAP_REVISION = "195c3a3e68faebb3e2088b9a79e79b43ddbda76b"
BATCH = 256
DIM = 512


def _load(path):
    """Cached vector, or None when absent (a missing file is a miss, even if it vanished just now)."""
    try:
        return np.load(path)
    except FileNotFoundError:
        return None


def _save(path, vec):
    """Write to a temp file in the same directory, then rename: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, vec)
        os.chmod(tmp, 0o644)   # mkstemp creates 0600; cache files are shared
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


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
            v = _load(self._path(t))
            if v is None:
                misses.setdefault(t, []).append(i)
            else:
                out[i] = v
        todo = list(misses)
        for lo in range(0, len(todo), BATCH):
            batch = todo[lo:lo + BATCH]
            if self._clap is None:
                self._clap = Clap(self.device, revision=self.revision)
            vecs = np.asarray(self._clap.embed_text(batch), "float32")
            for t, v in zip(batch, vecs):
                _save(self._path(t), v)
                out[misses[t]] = v
        return out
