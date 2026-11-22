"""rerun.py: hash guards, test-touch guard, tolerance rules (evaluation.run call is stubbed)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from autoresearch import leaderboard, provenance
from experiments.autoresearch import rerun

SPLIT = "mpd-dev"


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True,
                   capture_output=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Tiny repo + data root + one finished 'original' run and its leaderboard row."""
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir(); (data / "splits" / "v1").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "uv.lock").write_text("lock-v1")
    shutil.copy(Path(__file__).resolve().parents[2] / ".gitignore", repo / ".gitignore")  # real ignore rules
    _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "i")
    (repo / ".venv").mkdir(); (repo / "data" / "youtube_music").mkdir(parents=True)
    monkeypatch.setenv("MLIP_DATA", str(data))
    (data / "MANIFEST.json").write_text("{}")
    (data / "splits" / "v1" / f"{SPLIT}.jsonl").write_text("split")
    (data / "serving" / "index").mkdir(parents=True)
    (data / "serving" / "index" / "catalog.json").write_text('["a"]')
    cfg = {"name": "n", "method": "m:f", "split": SPLIT, "mode": "seeds", "catalog": "full", "seed": 0}
    run = provenance.start_run(cfg, repo=repo)
    metrics = {"aggregate": {"overall": {"precision@5": {"mean": 0.5, "lo": 0.4, "hi": 0.6}}},
               "sampling_seeds": [0], "test_touch": False}
    run.write_json("metrics.json", metrics)
    leaderboard.append({"run_id": run.run_id, "name": "n", "split": SPLIT, "catalog": "full",
                        "test_touch": False, "dirty": False,
                        "split_hash": provenance.file_hash(data / "splits" / "v1" / f"{SPLIT}.jsonl"),
                        "catalog_hash": provenance.file_hash(data / "serving" / "index" / "catalog.json")})
    return dict(repo=repo, data=data, run=run, metrics=metrics, cfg=cfg)


def _stub(monkeypatch, tmp_path, metrics, calls=None):
    def fake(cfg_path, worktree, *, test):
        if calls is not None:
            calls.append(dict(cfg=json.loads(Path(cfg_path).read_text()), test=test, wt=Path(worktree)))
        d = tmp_path / "rerun-dir"; d.mkdir(exist_ok=True)
        (d / "metrics.json").write_text(json.dumps(metrics))
        return d
    monkeypatch.setattr(rerun, "_run_eval", fake)


def test_exact_match_passes_and_cleans_worktree(world, monkeypatch, tmp_path):
    calls = []
    _stub(monkeypatch, tmp_path, world["metrics"], calls)
    res = rerun.rerun(world["run"].run_id, repo=world["repo"])
    assert res.matched and res.max_abs_diff == 0
    assert calls[0]["cfg"]["name"] == "rerun:n" and calls[0]["test"] is False
    assert not calls[0]["wt"].exists()                       # worktree removed


def test_symlinks_in_worktree(world, monkeypatch, tmp_path):
    seen = {}
    def fake(cfg_path, wt, **kw):
        seen["ym"] = (wt / "data" / "youtube_music").is_symlink()
        seen["venv"] = (wt / ".venv").is_symlink()
        seen["clean"] = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"], capture_output=True,
                                       text=True).stdout.strip() == ""
        d = tmp_path / "o"; d.mkdir(); (d / "metrics.json").write_text(json.dumps(world["metrics"])); return d
    monkeypatch.setattr(rerun, "_run_eval", fake)
    rerun.rerun(world["run"].run_id, repo=world["repo"])
    assert seen == {"ym": True, "venv": True, "clean": True}


@pytest.mark.parametrize("what", ["lock", "manifest", "split"])
def test_hash_mismatch_raises(world, monkeypatch, tmp_path, what):
    _stub(monkeypatch, tmp_path, world["metrics"])
    if what == "lock":
        (world["repo"] / "uv.lock").write_text("changed")
    elif what == "manifest":
        (world["data"] / "MANIFEST.json").write_text('{"x":1}')
    else:
        (world["data"] / "splits" / "v1" / f"{SPLIT}.jsonl").write_text("other")
    with pytest.raises(rerun.HashMismatch, match=what):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def _drifted(m, delta):
    out = json.loads(json.dumps(m)); out["aggregate"]["overall"]["precision@5"]["mean"] += delta; return out


def test_cpu_requires_exact(world, monkeypatch, tmp_path):
    world["run"].write_json("provenance.json", {**world["run"].read_json("provenance.json"), "cuda": None,
                                                "cuda_available": False})
    _stub(monkeypatch, tmp_path, _drifted(world["metrics"], 1e-9))
    assert not rerun.rerun(world["run"].run_id, repo=world["repo"]).matched


def test_cpu_fallback_on_cuda_build_requires_exact(world, monkeypatch, tmp_path):
    """Tolerance follows whether the run could use the GPU, not torch's build CUDA version."""
    world["run"].write_json("provenance.json", {**world["run"].read_json("provenance.json"), "cuda": "13.0",
                                                "cuda_available": False})
    _stub(monkeypatch, tmp_path, _drifted(world["metrics"], 1e-9))
    assert not rerun.rerun(world["run"].run_id, repo=world["repo"]).matched


def test_cuda_tolerance_1e6(world, monkeypatch, tmp_path):
    world["run"].write_json("provenance.json", {**world["run"].read_json("provenance.json"), "cuda": "13.0",
                                                "cuda_available": True})
    _stub(monkeypatch, tmp_path, _drifted(world["metrics"], 5e-7))
    assert rerun.rerun(world["run"].run_id, repo=world["repo"]).matched
    _stub(monkeypatch, tmp_path, _drifted(world["metrics"], 5e-6))
    assert not rerun.rerun(world["run"].run_id, repo=world["repo"]).matched


def test_test_touch_requires_explicit_flag(world, monkeypatch, tmp_path):
    rows = leaderboard.read(); rows[0]["test_touch"] = True
    lb = Path(leaderboard._default()); lb.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = []
    _stub(monkeypatch, tmp_path, world["metrics"], calls)
    with pytest.raises(PermissionError, match="allow-test-rerun"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])
    assert not calls
    rerun.rerun(world["run"].run_id, repo=world["repo"], allow_test_rerun=True)
    assert calls[0]["test"] is True


def _set_row(**kw):
    rows = leaderboard.read(); rows[0].update(kw)
    Path(leaderboard._default()).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_dirty_run_refused(world, monkeypatch, tmp_path):
    _stub(monkeypatch, tmp_path, world["metrics"])
    world["run"].write_json("provenance.json", {**world["run"].read_json("provenance.json"), "dirty": True})
    with pytest.raises(rerun.HashMismatch, match="dirty"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def test_catalog_hash_mismatch_or_missing_refused(world, monkeypatch, tmp_path):
    _stub(monkeypatch, tmp_path, world["metrics"])
    (world["data"] / "serving" / "index" / "catalog.json").write_text('["b"]')
    with pytest.raises(rerun.HashMismatch, match="catalog"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])
    _set_row(catalog_hash=None)
    with pytest.raises(rerun.HashMismatch, match="catalog"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def test_lock_at_recorded_sha_must_match_current(world, monkeypatch, tmp_path):
    _stub(monkeypatch, tmp_path, world["metrics"])
    (world["repo"] / "uv.lock").write_text("lock-v2")
    _git(world["repo"], "commit", "-qam", "deps")
    with pytest.raises(rerun.HashMismatch, match=r"uv.lock at .* differs.*dependencies"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def test_env_hash_mismatch_or_missing_refused(world, monkeypatch, tmp_path):
    _stub(monkeypatch, tmp_path, world["metrics"])
    monkeypatch.setattr(rerun, "env_hash", lambda: "other")
    with pytest.raises(rerun.HashMismatch, match="installed packages"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])
    monkeypatch.setattr(rerun, "env_hash", provenance.env_hash)
    prov = world["run"].read_json("provenance.json"); prov.pop("env_hash")
    world["run"].write_json("provenance.json", prov)
    with pytest.raises(rerun.HashMismatch, match="env_hash"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def test_checkpoint_change_refused(world, monkeypatch, tmp_path):
    _stub(monkeypatch, tmp_path, world["metrics"])
    ck = world["data"] / "autoresearch" / "checkpoints" / "adapter-a"
    ck.mkdir(parents=True); (ck / "weights.npz").write_bytes(b"w1")
    cfg = {**world["cfg"], "fallback_opts": {"checkpoint": "autoresearch/checkpoints/adapter-a"}}
    world["run"].write_json("config.json", cfg)
    prov = world["run"].read_json("provenance.json")
    world["run"].write_json("provenance.json", {**prov, "checkpoint_hashes": provenance.checkpoint_hashes(cfg)})
    _stub(monkeypatch, tmp_path, world["metrics"])
    assert rerun.rerun(world["run"].run_id, repo=world["repo"]).matched
    (ck / "weights.npz").write_bytes(b"w2")
    with pytest.raises(rerun.HashMismatch, match="checkpoint"):
        rerun.rerun(world["run"].run_id, repo=world["repo"])


def test_legacy_run_without_checkpoint_hashes_warns_and_compares(world, monkeypatch, tmp_path, capsys):
    ck = world["data"] / "autoresearch" / "checkpoints" / "adapter-a"
    ck.mkdir(parents=True); (ck / "weights.npz").write_bytes(b"w1")
    world["run"].write_json("config.json", {**world["cfg"], "checkpoint": "autoresearch/checkpoints/adapter-a"})
    prov = world["run"].read_json("provenance.json"); prov.pop("checkpoint_hashes", None)
    world["run"].write_json("provenance.json", {**prov, "cuda_available": False})
    _stub(monkeypatch, tmp_path, world["metrics"])
    monkeypatch.chdir(world["repo"])
    assert rerun.main([world["run"].run_id]) == 0
    out = capsys.readouterr()
    assert "WARNING: checkpoint hashes not recorded (legacy run): checkpoint files unverified" in out.err
    assert "MATCH" in out.out and "unverified-checkpoint" in out.out
    _stub(monkeypatch, tmp_path, _drifted(world["metrics"], 1e-3))   # metrics still compared
    res = rerun.rerun(world["run"].run_id, repo=world["repo"])
    assert not res.matched and res.unverified_checkpoint
