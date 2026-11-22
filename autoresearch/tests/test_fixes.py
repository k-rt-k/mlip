"""Final-review fixes in autoresearch core: env hash, determinism env, nvidia-smi timeout,
shared-lock leaderboard reads, test-touch log and atomic text-cache writes."""
import json
import os
import subprocess

import numpy as np

from autoresearch import leaderboard, provenance, text_cache


def test_env_hash_is_sorted_name_version_digest(monkeypatch):
    class D:
        def __init__(self, n, v):
            self.metadata, self.version = {"Name": n}, v
    monkeypatch.setattr(provenance.metadata, "distributions", lambda: [D("b", "2"), D("A", "1")])
    import hashlib
    assert provenance.env_hash() == hashlib.sha256(b"A==1\nb==2").hexdigest()
    monkeypatch.setattr(provenance.metadata, "distributions", lambda: [D("A", "1"), D("b", "3")])
    assert provenance.env_hash() != hashlib.sha256(b"A==1\nb==2").hexdigest()


def test_start_run_records_env_hash(tmp_path):
    from autoresearch.tests.test_core import _cfg, _repo
    run = provenance.start_run(_cfg(), repo=_repo(tmp_path / "r"), root=tmp_path / "runs")
    assert run.read_json("provenance.json")["env_hash"] == provenance.env_hash()


def test_seed_everything_sets_cublas_workspace(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    provenance.seed_everything(1)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    provenance.seed_everything(1)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


def test_nvidia_smi_has_timeout(monkeypatch):
    seen = {}

    def fake(cmd, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    monkeypatch.setattr(provenance.subprocess, "run", fake)
    assert provenance._nvidia_driver() is None and seen["timeout"] == 10


def test_read_skips_trailing_partial_line_and_takes_shared_lock(tmp_path, monkeypatch):
    p = tmp_path / "lb.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n" + '{"a": 2')
    locks = []
    real = leaderboard.fcntl.flock
    monkeypatch.setattr(leaderboard.fcntl, "flock", lambda f, op: (locks.append(op), real(f, op)))
    assert leaderboard.read(p) == [{"a": 1}]
    assert leaderboard.fcntl.LOCK_SH in locks


def test_test_touch_log_roundtrip(tmp_path):
    p = tmp_path / "touches.jsonl"
    leaderboard.log_test_touch({"run_id": "r1", "split": "ytm-test"}, p)
    leaderboard.log_test_touch({"run_id": "r2", "split": "mpd-test"}, p)
    assert [t["run_id"] for t in leaderboard.read_test_touches(p)] == ["r1", "r2"]
    assert all(t["event"] == "test_touch" and "time" in t for t in leaderboard.read_test_touches(p))


class _Clap:
    def __init__(self, *a, **k):
        pass

    def embed_text(self, texts):
        return np.ones((len(texts), 512), "float32") / np.sqrt(512)


def test_text_cache_writes_atomically(monkeypatch, tmp_path):
    monkeypatch.setattr(text_cache, "Clap", _Clap)
    replaced = []
    real = os.replace
    monkeypatch.setattr(text_cache.os, "replace", lambda a, b: (replaced.append((a, b)), real(a, b)))
    enc = text_cache.TextEncoder(cache_dir=tmp_path)
    enc.encode(["x"])
    (src, dst), = replaced
    assert os.path.dirname(src) == os.path.dirname(dst) and str(dst).endswith(".npy")
    assert os.stat(dst).st_mode & 0o777 == 0o644
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == [os.path.basename(dst)]


def test_text_cache_tolerates_file_vanishing(monkeypatch, tmp_path):
    monkeypatch.setattr(text_cache, "Clap", _Clap)
    enc = text_cache.TextEncoder(cache_dir=tmp_path)
    path = enc._path("y")
    real_load = text_cache.np.load

    def vanish(p, *a, **k):     # another worker removed the entry between exists() and load()
        if str(p) == str(path):
            raise FileNotFoundError(p)
        return real_load(p, *a, **k)
    path.parent.mkdir(parents=True)
    np.save(path, np.zeros(512, "float32"))
    monkeypatch.setattr(text_cache.np, "load", vanish)
    out = enc.encode(["y"])
    assert np.allclose(out[0], 1 / np.sqrt(512))   # treated as a miss and re-encoded
