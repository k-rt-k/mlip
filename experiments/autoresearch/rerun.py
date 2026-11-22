"""Reproduce a logged run in a detached worktree at its recorded commit and compare metrics.

CLI: python -m experiments.autoresearch.rerun <run_id> [--keep] [--allow-test-rerun]
Fails loudly if uv.lock, the data MANIFEST or the split file changed since the original run.
Exact metric match for CPU runs; |delta| <= 1e-6 when provenance records CUDA. The rerun appends its own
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
from autoresearch.paths import data_path
from autoresearch.provenance import file_hash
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


def _hash_or_none(p):
    return file_hash(p) if Path(p).exists() else None


def check_hashes(prov: dict, row: dict, repo) -> None:
    """Compare recorded lock, manifest and split hashes against current files."""
    cur = {"uv.lock": (prov.get("uv_lock_hash"), _hash_or_none(Path(repo) / "uv.lock")),
           "manifest": (prov.get("data_manifest_hash"), _hash_or_none(data_path("MANIFEST.json"))),
           "split": (row.get("split_hash"), _hash_or_none(split_path(row["split"])))}
    bad = [f"{k}: recorded {a} != current {b}" for k, (a, b) in cur.items() if a != b]
    if bad:
        raise HashMismatch("hash mismatch (" + "; ".join(bad) + ")")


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


def _run_eval(cfg_path, worktree, *, test, sampling_seeds) -> Path:
    """Run evaluation.run inside the worktree; return the new run directory."""
    cmd = [sys.executable, "-m", "evaluation.run", "--config", str(cfg_path),
           "--sampling-seeds", str(sampling_seeds)] + (["--test"] if test else [])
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
    check_hashes(prov, row, repo)
    tmp = Path(tempfile.mkdtemp(prefix="rerun-"))
    wt = tmp / "wt"
    try:
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(wt), prov["sha"]],
                       check=True, capture_output=True)
        _link_into(repo, wt)
        cfg_path = tmp / "config.json"             # JSON is valid YAML; kept outside the tree
        cfg_path.write_text(json.dumps({**cfg, "name": f"rerun:{cfg['name']}"}))
        new_dir = _run_eval(cfg_path, wt, test=test, sampling_seeds=len(metrics["sampling_seeds"]))
        new = json.loads((Path(new_dir) / "metrics.json").read_text())
    finally:
        if not keep:
            subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)], capture_output=True)
            shutil.rmtree(tmp, ignore_errors=True)
    tol = CUDA_TOL if prov.get("cuda") else 0.0
    diff = max_diff(metrics, new)
    return RerunResult(diff <= tol, diff, tol, Path(new_dir), run_id)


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
          f"(tol {res.tol:g}); rerun dir {res.run_dir}")
    return 0 if res.matched else 1


if __name__ == "__main__":
    sys.exit(main())
