"""Title-bucket slicing in compare: keeps the right ids, recomputes pop, CLI wiring."""
import copy

import pytest

from experiments.autoresearch import compare as cmp

# titles by bucket (sha256 of normalised title): a,f -> 0; p -> 1; b -> 6; c -> 3
TITLES = {"e1": "a", "e2": "a", "e3": "f", "e4": "p", "e5": "b", "e6": "c", "e7": None}
GROUPS = {"e1": ("pid:1", 5), "e2": ("pid:1", 20), "e3": ("pid:2", 5), "e4": ("pid:3", 20),
          "e5": ("pid:4", 5), "e6": ("pid:5", 20)}


def _run(run_id, p5, pop):
    per = {e: {"precision@5": p5 + i * 0.01, "hit_rate@5": 1.0, "ndcg@5": p5, "recall@50": p5,
               "pop_median@5": pop + i, "group": g, "n_seeds": n}
           for i, (e, (g, n)) in enumerate(GROUPS.items())}
    cfg = {"split": "dev", "catalog": "c", "mode": "m"}
    metrics = {"split_hash": "s", "catalog_hash": "c", "dirty": False,
               "aggregate": {"overall": {"pop_median@5": {"mean": 999.0}, "precision@5": {"mean": p5}}}}
    return {"run_id": run_id, "config": cfg, "provenance": {}, "metrics": metrics, "per_example": per}


def _titles():
    return {e: t for e, t in TITLES.items() if t is not None}


def test_slice_keeps_only_bucket_ids_and_recomputes_pop():
    a, b = _run("a", 0.1, 10.0), _run("b", 0.3, 20.0)
    a0 = copy.deepcopy(a)
    sa, sb = cmp.slice_runs(a, b, frozenset({0, 1}), _titles())
    assert set(sa["per_example"]) == set(sb["per_example"]) == {"e1", "e2", "e3", "e4"}
    assert sa["metrics"]["aggregate"]["overall"]["pop_median@5"]["mean"] == pytest.approx(11.5)
    assert sb["metrics"]["aggregate"]["overall"]["pop_median@5"]["mean"] == pytest.approx(21.5)
    ov = sa["metrics"]["aggregate"]["overall"]
    assert ov["precision@5"]["mean"] == pytest.approx(0.115)  # recomputed from kept examples (0.1 + .01*i, i=0..3)
    assert ov["precision@5"]["lo"] is not None
    assert "n_seeds=5" in sa["metrics"]["aggregate"] and "n_seeds=20" in sa["metrics"]["aggregate"]
    assert sa["run_id"] == "a" and sa["config"] == a["config"]
    assert a == a0  # inputs untouched


def test_compare_on_slice_uses_kept_subset():
    a, b = _run("a", 0.1, 10.0), _run("b", 0.3, 20.0)
    sa, sb = cmp.slice_runs(a, b, frozenset({0, 1}), _titles())
    res = cmp.compare(sa, sb, n_boot=50)
    assert res["deltas"]["overall"]["precision@5"]["delta"] == pytest.approx(0.2)
    assert res["pop_median"] == (pytest.approx(11.5), pytest.approx(21.5))


def test_empty_slice_gives_none_pop():
    sa, _ = cmp.slice_runs(_run("a", 0.1, 10.0), _run("b", 0.3, 20.0), frozenset({7}), _titles())
    assert sa["per_example"] == {}
    assert sa["metrics"]["aggregate"]["overall"]["pop_median@5"]["mean"] is None


def test_split_titles_omits_null_prompts(tmp_path, monkeypatch):
    d = tmp_path / "splits" / "v1"
    d.mkdir(parents=True)
    (d / "dev.jsonl").write_text('{"example_id":"x","prompt":"a"}\n{"example_id":"y","prompt":null}\n')
    monkeypatch.setattr(cmp, "data_path", lambda *p: tmp_path.joinpath(*p))
    assert cmp.split_titles("dev") == {"x": "a"}


def _wire(monkeypatch, runs, split_hash="s"):
    monkeypatch.setattr(cmp, "load_run", lambda rid: runs[rid])
    monkeypatch.setattr(cmp, "file_hash", lambda p: split_hash)
    monkeypatch.setattr(cmp, "_split_path", lambda split: split)


def test_cli_title_buckets(monkeypatch, capsys):
    runs = {"a": _run("a", 0.1, 10.0), "b": _run("b", 0.3, 20.0)}
    _wire(monkeypatch, runs)
    monkeypatch.setattr(cmp, "split_titles", lambda split: _titles())
    rc = cmp.main(["a", "b", "--n-boot", "50", "--title-buckets", "0,1"])
    out = capsys.readouterr().out
    assert "slice: title buckets {0, 1}: 3 playlists, 4 examples kept" in out
    assert rc in (0, 1)


def test_cli_without_flag_has_no_slice_header(monkeypatch, capsys):
    runs = {"a": _run("a", 0.1, 10.0), "b": _run("b", 0.3, 20.0)}
    monkeypatch.setattr(cmp, "load_run", lambda rid: runs[rid])
    cmp.main(["a", "b", "--n-boot", "50"])
    assert "slice:" not in capsys.readouterr().out


def test_cli_title_buckets_refuses_changed_split_before_header(monkeypatch, capsys):
    runs = {"a": _run("a", 0.1, 10.0), "b": _run("b", 0.3, 20.0)}
    _wire(monkeypatch, runs, split_hash="other")
    monkeypatch.setattr(cmp, "split_titles", lambda split: _titles())
    with pytest.raises(SystemExit) as e:
        cmp.main(["a", "b", "--title-buckets", "0,1"])
    assert "split_hash mismatch" in str(e.value) and "slice:" not in capsys.readouterr().out


def test_cli_incomparable_pair_prints_no_slice_header(monkeypatch, capsys):
    runs = {"a": _run("a", 0.1, 10.0), "b": _run("b", 0.3, 20.0)}
    runs["b"]["metrics"]["catalog_hash"] = "zzz"
    _wire(monkeypatch, runs)
    monkeypatch.setattr(cmp, "split_titles", lambda split: _titles())
    with pytest.raises(SystemExit):
        cmp.main(["a", "b", "--title-buckets", "0,1"])
    assert "slice:" not in capsys.readouterr().out
