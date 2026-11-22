"""Run directories with config, git, lockfile, data, checkpoint and environment provenance."""
import hashlib
import json
import os
import random
import secrets
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml

from autoresearch.checkpoints import checkpoint_hashes
from autoresearch.paths import data_path

REQUIRED_KEYS = ("name", "method", "split", "mode", "catalog", "seed")


def load_config(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED_KEYS if k not in (cfg or {})]
    if missing:
        raise ValueError(f"config {path} missing keys: {missing}")
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout


def git_state(repo=".") -> dict:
    sha = _git(repo, "rev-parse", "HEAD").strip()
    # Tracked changes or untracked, non-ignored files both count: a new method file must be committed.
    dirty = bool(_git(repo, "status", "--porcelain").strip())
    return {"sha": sha, "dirty": dirty}


def env_hash() -> str:
    """sha256 over the sorted `name==version` lines of every installed distribution."""
    pins = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    # cuBLAS needs a fixed workspace for deterministic GEMMs; must be set before the first CUDA call.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def _env_versions() -> dict:
    """`cuda` is torch's build CUDA version; `cuda_available` whether this run could use the GPU."""
    info = {"python": sys.version.split()[0], "torch": None, "cuda": None, "cuda_available": False}
    try:
        import torch
        info["torch"], info["cuda"] = torch.__version__, torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return info


def _nvidia_driver():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


@dataclass
class RunDir:
    path: Path
    run_id: str

    def write_json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=2, sort_keys=True))

    def read_json(self, name: str):
        return json.loads((self.path / name).read_text())


def start_run(cfg: dict, *, repo=".", allow_dirty=False, root=None) -> RunDir:
    state = git_state(repo)
    if state["dirty"] and not allow_dirty:
        raise RuntimeError("dirty tree")
    chash = config_hash(cfg)
    # Microseconds + random suffix keep ids unique when parallel workers start identical configs.
    run_id = (f"{datetime.now():%Y%m%d-%H%M%S-%f}-{chash[:6]}-{state['sha'][:7]}-{secrets.token_hex(2)}")
    root = Path(root) if root else data_path("autoresearch", "runs")
    run = RunDir(path=root / run_id, run_id=run_id)
    run.path.mkdir(parents=True, exist_ok=False)
    lock, manifest = Path(repo) / "uv.lock", data_path("MANIFEST.json")
    run.write_json("config.json", cfg)
    run.write_json("provenance.json", {
        **state, "config_hash": chash,
        "uv_lock_hash": file_hash(lock) if lock.exists() else None,
        "data_manifest_hash": file_hash(manifest) if manifest.exists() else None,
        "checkpoint_hashes": checkpoint_hashes(cfg),
        **_env_versions(), "env_hash": env_hash(), "nvidia_driver": _nvidia_driver(), "seed": cfg.get("seed"),
    })
    return run
