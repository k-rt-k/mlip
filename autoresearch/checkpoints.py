"""Checkpoint directories: provenance hashes for configs that load them, and atomic writes for trainers.

A config names a checkpoint with a `checkpoint:` key (dir relative to the data root) at any depth
(e.g. `fallback_opts.checkpoint`). Trainers write a new directory once: tmp dir, then rename; an
existing directory is never overwritten.
"""
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from autoresearch.paths import data_path


def config_checkpoints(cfg) -> list[str]:
    """Every `checkpoint` string value in a (nested) config, sorted."""
    out = []
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if k == "checkpoint" and isinstance(v, str):
                out.append(v)
            else:
                out += config_checkpoints(v)
    elif isinstance(cfg, list):
        for v in cfg:
            out += config_checkpoints(v)
    return sorted(set(out))


def checkpoint_hashes(cfg) -> dict:
    """{"<checkpoint>/<file>": sha256} for every file under each checkpoint dir ({dir: None} if missing)."""
    from autoresearch.provenance import file_hash
    out = {}
    for ck in config_checkpoints(cfg):
        d = data_path(ck)
        if not d.is_dir():
            out[ck] = None
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[f"{ck.rstrip('/')}/{p.relative_to(d).as_posix()}"] = file_hash(p)
    return out


@contextmanager
def atomic_dir(out):
    """Yield a temp dir beside `out`; rename it to `out` on success, delete it on error.
    Refuses (FileExistsError) when `out` already exists: retrain under a new config instead."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; checkpoints are never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}.tmp"))
    try:
        yield tmp
        os.chmod(tmp, 0o755)   # mkdtemp creates 0700
        if out.exists():
            raise FileExistsError(f"{out} appeared while writing; checkpoints are never overwritten")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
