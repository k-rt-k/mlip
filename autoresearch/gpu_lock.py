"""Cross-process GPU admission: 1 train + 2 infer slots, as flock files under the data root.

Wrap GPU work: `with gpu_slot("train"): ...`. Locks die with the process, so a crash never leaks a slot.
"""
import fcntl
import os
import time
from pathlib import Path
from contextlib import contextmanager

from autoresearch.paths import data_path

CAPACITY = {"train": 1, "infer": 2}


@contextmanager
def gpu_slot(kind: str, *, root=None, timeout=None, label=None, poll=5.0):
    """Hold one `kind` slot ("train" | "infer"); poll every `poll` s, TimeoutError after `timeout` s."""
    if kind not in CAPACITY:
        raise ValueError(f"kind must be one of {sorted(CAPACITY)}, got {kind!r}")
    d = (data_path() if root is None else Path(root)) / "autoresearch" / "gpu"
    d.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        for i in range(CAPACITY[kind]):
            f = open(d / f"{kind}-{i}.lock", "a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            f.seek(0)
            f.truncate()
            f.write(f"{os.getpid()} {label or os.environ.get('MLIP_RUN_LABEL', '')}\n")
            f.flush()
            try:
                yield i
            finally:
                f.seek(0)
                f.truncate()
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"no free {kind} GPU slot")
        time.sleep(poll if deadline is None else min(poll, max(deadline - time.monotonic(), 0)))
