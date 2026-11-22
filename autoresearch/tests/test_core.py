import json, subprocess
from autoresearch import paths, provenance, leaderboard

def test_data_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MLIP_DATA", str(tmp_path))
    assert paths.data_root() == tmp_path
    assert paths.data_path("a", "b") == tmp_path / "a" / "b"

def test_config_hash_is_order_independent():
    assert provenance.config_hash({"a": 1, "b": [1, 2]}) == provenance.config_hash({"b": [1, 2], "a": 1})
    assert provenance.config_hash({"a": 1}) != provenance.config_hash({"a": 2})

def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f").write_text("x")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"], check=True)
    return tmp_path

def test_start_run_refuses_dirty_tree(tmp_path):
    repo = _repo(tmp_path / "r"); (repo / "f").write_text("changed")
    cfg = {"name": "t", "method": "m", "split": "s", "mode": "seeds", "catalog": "full", "seed": 0}
    try:
        provenance.start_run(cfg, repo=repo, root=tmp_path / "runs"); raise AssertionError
    except RuntimeError as e:
        assert "dirty" in str(e)

def test_start_run_records_provenance(tmp_path):
    repo = _repo(tmp_path / "r")
    cfg = {"name": "t", "method": "m", "split": "s", "mode": "seeds", "catalog": "full", "seed": 3}
    run = provenance.start_run(cfg, repo=repo, root=tmp_path / "runs")
    prov = run.read_json("provenance.json")
    assert prov["dirty"] is False and len(prov["sha"]) == 40 and prov["seed"] == 3
    assert run.read_json("config.json") == cfg
    assert provenance.config_hash(cfg)[:6] in run.run_id

def test_leaderboard_roundtrip(tmp_path):
    p = tmp_path / "lb.jsonl"
    leaderboard.append({"a": 1}, p); leaderboard.append({"a": 2}, p)
    assert [r["a"] for r in leaderboard.read(p)] == [1, 2]


def _cfg():
    return {"name": "t", "method": "m", "split": "s", "mode": "seeds", "catalog": "full", "seed": 0}


def test_start_run_refuses_untracked_file(tmp_path):
    repo = _repo(tmp_path / "r"); (repo / "new_method.py").write_text("x")
    try:
        provenance.start_run(_cfg(), repo=repo, root=tmp_path / "runs"); raise AssertionError
    except RuntimeError as e:
        assert "dirty" in str(e)


def test_start_run_allows_ignored_file(tmp_path):
    repo = _repo(tmp_path / "r")
    (repo / ".gitignore").write_text("*.log\n")
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "g"], check=True)
    (repo / "out.log").write_text("x")
    assert provenance.git_state(repo)["dirty"] is False
    provenance.start_run(_cfg(), repo=repo, root=tmp_path / "runs")

def test_start_run_same_second_identical_config_distinct_ids(tmp_path):
    repo = _repo(tmp_path / "r")
    cfg = {"name": "t", "method": "m", "split": "s", "mode": "seeds", "catalog": "full", "seed": 3}
    ids = {provenance.start_run(cfg, repo=repo, root=tmp_path / "runs").run_id for _ in range(5)}
    assert len(ids) == 5
    sha = provenance.git_state(repo)["sha"][:7]
    assert all(provenance.config_hash(cfg)[:6] in i and sha in i for i in ids)
