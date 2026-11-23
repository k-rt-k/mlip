"""compare.py: comparability guards, paired deltas per slice and the merge rule."""
import json

import pytest

from experiments.autoresearch import compare

CFG = {"name": "n", "method": "m:f", "split": "mpd-dev", "mode": "seeds", "catalog": "full", "seed": 0}


def _per_ex(p5, pop=10.0, n=40):
    return {f"e{i}": {"n_seeds": 5 if i % 2 else 20, "group": f"pid:{i // 2}",
                      "precision@5": p5(i), "hit_rate@5": p5(i), "ndcg@5": p5(i), "recall@50": p5(i),
                      "pop_median@5": pop} for i in range(n)}


def _write(root, run_id, per_ex, pop, cfg=None, dirty=False, split_hash="s" * 64, catalog_hash="c" * 64):
    d = root / "autoresearch" / "runs" / run_id
    d.mkdir(parents=True)
    agg = {"overall": {"pop_median@5": {"mean": pop, "lo": pop, "hi": pop}}}
    files = {"config.json": cfg or CFG, "provenance.json": {"dirty": dirty, "sha": "x" * 40},
             "per_example.json": per_ex,
             "metrics.json": {"aggregate": agg, "split_hash": split_hash, "catalog_hash": catalog_hash,
                              "dirty": dirty}}
    for name, obj in files.items():
        (d / name).write_text(json.dumps(obj))
    return run_id


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("MLIP_DATA", str(tmp_path))
    return tmp_path


def test_clear_win_merges(root):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    b = _write(root, "b", _per_ex(lambda i: 0.4 if i % 3 else 0.2), 9.0)
    res = compare.compare(compare.load_run(a), compare.load_run(b), n_boot=200)
    assert res["merge"] is True and res["reasons"] == []
    assert set(res["deltas"]) == {"overall", "n_seeds=5", "n_seeds=20"}
    assert set(res["deltas"]["overall"]) == set(compare.METRICS)
    assert res["deltas"]["overall"]["precision@5"]["lo"] > 0       # b - a, not a - b
    out = compare.render(res)
    assert "MERGE" in out and "NO-MERGE" not in out


def test_ci_touching_zero_is_no_merge(root):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    b = _write(root, "b", _per_ex(lambda i: 1.0 if i == 0 else 0.0), 10.0)
    res = compare.compare(compare.load_run(a), compare.load_run(b), n_boot=200)
    assert res["merge"] is False and any("lower bound" in r for r in res["reasons"])
    assert "NO-MERGE" in compare.render(res)


@pytest.mark.parametrize("pop_b,ok", [(8.0, True), (7.9, False)])
def test_pop_median_guardrail_is_minus_20_percent(root, pop_b, ok):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    b = _write(root, "b", _per_ex(lambda i: 0.5), pop_b)
    res = compare.compare(compare.load_run(a), compare.load_run(b), n_boot=200)
    assert res["merge"] is ok
    assert ok or any("pop_median@5" in r for r in res["reasons"])


@pytest.mark.parametrize("change", [
    {"cfg": {**CFG, "split": "ytm-test"}}, {"cfg": {**CFG, "catalog": "sub"}}, {"cfg": {**CFG, "mode": "both"}},
    {"split_hash": "t" * 64}, {"catalog_hash": "d" * 64}, {"catalog_hash": None}, {"dirty": True}])
def test_refuses_incomparable_or_dirty(root, change):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    b = _write(root, "b", _per_ex(lambda i: 0.5), 10.0, **change)
    with pytest.raises(compare.Incomparable):
        compare.compare(compare.load_run(a), compare.load_run(b))


def test_refuses_mismatched_groups(root):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    pe = _per_ex(lambda i: 0.5)
    pe["e0"]["group"] = "pid:999"
    b = _write(root, "b", pe, 10.0)
    with pytest.raises(ValueError, match="group"):
        compare.compare(compare.load_run(a), compare.load_run(b))


def test_cli_exit_codes(root, capsys):
    a = _write(root, "a", _per_ex(lambda i: 0.0), 10.0)
    b = _write(root, "b", _per_ex(lambda i: 0.5), 10.0)
    assert compare.main([a, b, "--n-boot", "100"]) == 0
    assert compare.main([b, a, "--n-boot", "100"]) == 1
    d = _write(root, "d", _per_ex(lambda i: 0.5), 10.0, dirty=True)
    with pytest.raises(SystemExit, match="refused"):
        compare.main([a, d])
