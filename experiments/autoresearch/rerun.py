"""Reproduce a logged run in a detached worktree at its recorded commit and compare metrics.

CLI: python -m experiments.autoresearch.rerun <run_id> [--keep] [--allow-test-rerun]
Refuses dirty runs, and runs whose inputs changed since the original: uv.lock (recorded hash, and
the lock at the recorded sha vs the current one), the installed-package env_hash, the stored data
MANIFEST.json file (not re-hashed against the data), the split file, the catalog file (catalog_hash)
and every file of each checkpoint the config loads (checkpoint_hashes; a legacy run without them is
rerun with a WARNING and its result line marked `unverified-checkpoint`).
Exact metric match for CPU runs; |delta| <= 1e-6 when the run had a usable GPU (`cuda_available`;
older runs: torch's build CUDA version). The rerun appends its own
leaderboard row (name prefixed `rerun:`); rerunning a test-touch run is a new logged test touch.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from autoresearch import leaderboard
from autoresearch.checkpoints import checkpoint_hashes
from autoresearch.paths import data_path
from autoresearch.provenance import env_hash, file_hash
from evaluation.catalog_store import catalog_hash
from evaluation.run import split_path

CUDA_TOL = 1e-6


class HashMismatch(RuntimeError):
    """Inputs changed since the original run, so a rerun would not be comparable."""


@dataclass
class RerunResult:
    matched: bool
    max_abs_diff: float
    tol: float
    run_dir: Path
    original: str
    unverified_checkpoint: bool = False


def _hash_or_none(p):
    return file_hash(p) if Path(p).exists() else None


def _lock_at(repo, sha):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:uv.lock"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def check_hashes(prov: dict, row: dict, repo, cfg=None) -> bool:
    """Refuse dirty runs and any recorded lock, environment, manifest, split, catalog or checkpoint hash
    that differs from the current state. Returns True when the config loads checkpoints but the run
    predates `checkpoint_hashes` (legacy: checkpoint files unverified, rerun allowed)."""
    bad = []
    if prov.get("dirty") or row.get("dirty"):
        bad.append("run is dirty (uncommitted code), so its sha does not reproduce it")
    lock = Path(repo) / "uv.lock"
    if _lock_at(repo, prov["sha"]) != (lock.read_bytes() if lock.exists() else None):
        bad.append(f"uv.lock at {prov['sha'][:7]} differs from the current uv.lock: dependencies changed "
                   "since the run (experiments must not change dependencies)")
    if prov.get("env_hash") is None:
        bad.append("no env_hash recorded (run predates environment tracking)")
    elif prov["env_hash"] != env_hash():
        bad.append("env_hash differs: the installed packages differ from the run's environment "
                   "(run `uv sync --group gpu` against the recorded uv.lock)")
    cur = {"uv.lock": (prov.get("uv_lock_hash"), _hash_or_none(lock)),
           "manifest": (prov.get("data_manifest_hash"), _hash_or_none(data_path("MANIFEST.json"))),
           "split": (row.get("split_hash"), _hash_or_none(split_path(row["split"]))),
           "catalog": (row.get("catalog_hash"), catalog_hash(row.get("catalog", "full")))}
    bad += [f"{k}: recorded {a} != current {b}" for k, (a, b) in cur.items() if a is None or a != b]
    ck = checkpoint_hashes(cfg or {})
    legacy = bool(ck) and prov.get("checkpoint_hashes") is None
    if not legacy and (prov.get("checkpoint_hashes") or {}) != ck:
        bad.append("checkpoint files differ from the run's checkpoint_hashes (retrained or edited in place)")
    if bad:
        raise HashMismatch("refusing rerun (" + "; ".join(bad) + ")")
    return legacy


def max_diff(a, b) -> float:
    """Largest absolute numeric difference between two nested JSON values (inf on structure mismatch)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return float("inf")
        return max((max_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max((max_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b)
    return 0.0 if a == b else float("inf")


def _run_eval(cfg_path, worktree, *, test) -> Path:
    """Run evaluation.run inside the worktree (sampling seeds come from the config); return the run dir."""
    cmd = [sys.executable, "-m", "evaluation.run", "--config", str(cfg_path)] + (["--test"] if test else [])
    out = subprocess.run(cmd, cwd=worktree, check=True, capture_output=True, text=True).stdout
    return Path(re.search(r"^run dir: (.+)$", out, re.M).group(1))


def _link_into(repo: Path, wt: Path) -> None:
    """Share untracked/ignored inputs: data/youtube_music (only) and the main worktree's .venv."""
    ym = repo / "data" / "youtube_music"
    if ym.exists():
        (wt / "data").mkdir(exist_ok=True)
        (wt / "data" / "youtube_music").symlink_to(ym.resolve())
    if (repo / ".venv").exists():
        (wt / ".venv").symlink_to((repo / ".venv").resolve())


def rerun(run_id, *, keep=False, allow_test_rerun=False, repo=".") -> RerunResult:
    repo = Path(repo).resolve()
    run_dir = data_path("autoresearch", "runs", run_id)
    prov = json.loads((run_dir / "provenance.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    row = next((r for r in leaderboard.read() if r["run_id"] == run_id), None)
    if row is None:
        raise LookupError(f"run {run_id} has no leaderboard row")
    test = bool(row["test_touch"] or metrics.get("test_touch"))
    if test and not allow_test_rerun:
        raise PermissionError(f"{run_id} is a test-touch run; rerunning logs a NEW test touch. "
                              "Pass --allow-test-rerun to proceed.")
    unverified = check_hashes(prov, row, repo, cfg)
    if unverified:
        print("WARNING: checkpoint hashes not recorded (legacy run): checkpoint files unverified",
              file=sys.stderr, flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="rerun-"))
    wt = tmp / "wt"
    try:
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(wt), prov["sha"]],
                       check=True, capture_output=True)
        _link_into(repo, wt)
        cfg_path = tmp / "config.json"             # JSON is valid YAML; kept outside the tree
        cfg_path.write_text(json.dumps({**cfg, "name": f"rerun:{cfg['name']}"}))
        new_dir = _run_eval(cfg_path, wt, test=test)
        new = json.loads((Path(new_dir) / "metrics.json").read_text())
    finally:
        if not keep:
            subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)], capture_output=True)
            shutil.rmtree(tmp, ignore_errors=True)
    tol = CUDA_TOL if prov.get("cuda_available", bool(prov.get("cuda"))) else 0.0
    diff = max_diff(metrics, new)
    return RerunResult(diff <= tol, diff, tol, Path(new_dir), run_id, unverified)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--keep", action="store_true", help="keep the temporary worktree")
    ap.add_argument("--allow-test-rerun", action="store_true", help="permit rerunning a test-touch run")
    a = ap.parse_args(argv)
    try:
        res = rerun(a.run_id, keep=a.keep, allow_test_rerun=a.allow_test_rerun)
    except (HashMismatch, PermissionError, LookupError) as err:
        sys.exit(f"rerun refused: {err}")
    print(f"{'MATCH' if res.matched else 'MISMATCH'}: max |delta| = {res.max_abs_diff:.3g} "
          f"(tol {res.tol:g}); rerun dir {res.run_dir}" + (" [unverified-checkpoint]" if res.unverified_checkpoint else ""))
    return 0 if res.matched else 1


if __name__ == "__main__":
    sys.exit(main())
