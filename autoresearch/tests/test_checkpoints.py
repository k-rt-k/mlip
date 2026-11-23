"""Checkpoint provenance (checkpoint_hashes) and atomic checkpoint directories."""
import json
import subprocess

import pytest

from autoresearch import checkpoints, provenance


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MLIP_DATA", str(tmp_path / "data"))
    ck = tmp_path / "data" / "autoresearch" / "checkpoints"
    for name, files in {"adapter-a": {"weights.npz": b"w", "meta.json": b"{}"},
                        "ltr-b": {"models.pkl": b"m", "sub/x.bin": b"x"}}.items():
        for f, body in files.items():
            (ck / name / f).parent.mkdir(parents=True, exist_ok=True)
            (ck / name / f).write_bytes(body)
    return tmp_path / "data"


CFG = {"name": "n", "method": "m:f", "split": "mpd-dev", "mode": "prompt", "catalog": "full", "seed": 0,
       "checkpoint": "autoresearch/checkpoints/ltr-b",
       "fallback_opts": {"checkpoint": "autoresearch/checkpoints/adapter-a"}}


def test_hashes_every_file_in_top_and_nested_checkpoints(data):
    h = checkpoints.checkpoint_hashes(CFG)
    assert sorted(h) == ["autoresearch/checkpoints/adapter-a/meta.json",
                         "autoresearch/checkpoints/adapter-a/weights.npz",
                         "autoresearch/checkpoints/ltr-b/models.pkl",
                         "autoresearch/checkpoints/ltr-b/sub/x.bin"]
    assert h["autoresearch/checkpoints/ltr-b/models.pkl"] == provenance.file_hash(
        data / "autoresearch/checkpoints/ltr-b/models.pkl")


def test_no_checkpoint_no_hashes(data):
    assert checkpoints.checkpoint_hashes({"name": "n", "opts": {"k": 1}}) == {}


def test_missing_checkpoint_dir_recorded_as_none(data):
    assert checkpoints.checkpoint_hashes({"checkpoint": "autoresearch/checkpoints/nope"}) == {
        "autoresearch/checkpoints/nope": None}


def test_start_run_records_checkpoint_hashes(data, tmp_path):
    repo = tmp_path / "r"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"],
                   check=True)
    run = provenance.start_run(CFG, repo=repo, root=tmp_path / "runs")
    prov = run.read_json("provenance.json")
    assert prov["checkpoint_hashes"] == checkpoints.checkpoint_hashes(CFG)
    assert isinstance(prov["cuda_available"], bool)


def test_atomic_dir_writes_then_renames(tmp_path):
    out = tmp_path / "ck" / "adapter-x"
    with checkpoints.atomic_dir(out) as tmp:
        assert not out.exists()
        (tmp / "meta.json").write_text(json.dumps({"a": 1}))
    assert json.loads((out / "meta.json").read_text()) == {"a": 1}
    assert [p.name for p in out.parent.iterdir()] == ["adapter-x"]


def test_atomic_dir_failure_leaves_nothing(tmp_path):
    out = tmp_path / "ck" / "adapter-x"
    with pytest.raises(ValueError):
        with checkpoints.atomic_dir(out) as tmp:
            (tmp / "w").write_text("partial")
            raise ValueError
    assert not out.exists() and list(out.parent.iterdir()) == []


def test_atomic_dir_refuses_existing(tmp_path):
    out = tmp_path / "adapter-x"
    out.mkdir()
    with pytest.raises(FileExistsError):
        with checkpoints.atomic_dir(out):
            pass
