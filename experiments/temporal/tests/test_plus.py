"""clap_plus wiring of the temporal study: harness specs, top-50 ranks, saved-run reuse."""
import json
from types import SimpleNamespace

from experiments.temporal import common
from experiments.temporal.encoder_gap import HARNESS, MODES, top50_ranks


def test_harness_spec_reads_committed_clap_plus_configs():
    spec, mode, extra = common.harness_spec("clap_plus_seeds")
    assert spec.endswith("clap_plus:clap_plus") and mode == "seeds"
    assert extra["seeds"] == {"candidate_k": 5000, "beta": 4.0} and extra["both"]["w"] == 0.3
    assert "name" not in extra and "split" not in extra
    assert common.harness_spec("clap_plus_text")[1] == "prompt"
    assert common.knn_spec()[2] == {"alpha": 0.3, "gamma": 0.5}


def test_plus_methods_are_harness_methods_with_their_modes():
    assert set(common.PLUS) <= set(HARNESS) and {m: MODES[m] for m in common.PLUS} == common.PLUS
    assert set(common.RUN_METHODS) == set(common.METHODS) | set(common.PLUS)


def test_run_configs_exist_for_every_method_and_catalog():
    from experiments.temporal import distractors, intervention
    for m in common.RUN_METHODS:
        assert distractors.config_path(m).exists()
        for k in intervention.CATALOGS:
            assert intervention.config_path(m, k).exists()


def test_top50_ranks():
    ex = [SimpleNamespace(example_id="e", hidden_keys=["a", "b", "c"])]
    assert top50_ranks(ex, {"e": ["x", "b"]}, {"a", "b"}) == {"e": {"a": 51, "b": 2, "c": None}}


def test_ensure_runs_reuses_logged_and_scores_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "temporal_dir", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr(common, "data_path", lambda *p: tmp_path.joinpath(*p), raising=False)
    import autoresearch.paths
    monkeypatch.setattr(autoresearch.paths, "data_path", lambda *p: tmp_path.joinpath(*p))
    (tmp_path / "log.json").write_text(json.dumps({"old": "run-old"}))
    cfgs = {}
    for n in ("old", "new"):
        cfgs[n] = tmp_path / f"{n}.yaml"
        cfgs[n].write_text(f"name: {n}\nmethod: m:f\nsplit: ytm-test\nmode: seeds\ncatalog: full\nseed: 0\n")
    scored = []
    import evaluation.run
    monkeypatch.setattr(evaluation.run, "run_config",
                        lambda cfg, **kw: scored.append(cfg["name"]) or SimpleNamespace(run_id=f"run-{cfg['name']}"))
    out = common.ensure_runs("log.json", cfgs, reuse=True)
    assert scored == ["new"] and out["old"].name == "run-old" and out["new"].name == "run-new"
    assert json.loads((tmp_path / "log.json").read_text()) == {"old": "run-old", "new": "run-new"}
    common.ensure_runs("log.json", cfgs, reuse=False)
    assert scored == ["new", "old", "new"]
