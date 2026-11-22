"""Run CLI, RunContext and baseline-method tests on tiny stores (never the real catalog)."""
import json
import subprocess

import numpy as np
import pytest

import evaluation.run as run_mod
import evaluation.run_context as rc
import experiments.autoresearch.methods.baselines as baselines
from autoresearch import leaderboard
from evaluation.catalog_store import CatalogStore
from evaluation.examples import Example, mask_inputs, save_examples
from evaluation.run_context import RunContext
from retrieval.gpu_rank import NumpyExactIndex


def _unit(v):
    v = np.asarray(v, "float32")
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---- deployed_fusion on a 4-vector store ------------------------------------------------

V4 = _unit([[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0], [0.7, 0, 0.71414284]])


def _store4():
    ids = ["a", "b", "c", "d"]
    return CatalogStore(ids, V4, ["ka", "kb", "kc", "kd"], np.zeros(4, "int64"), ["", "", "", ""],
                        {i: n for n, i in enumerate(ids)})


def _ctx(store, texts=None, direct=None):
    enc = (lambda ts: np.stack([texts[t] for t in ts])) if texts else None
    return RunContext(store, encode_text=enc, direct_seeds=direct or {})


def test_deployed_fusion_hand_computed_order():
    store = _store4()
    e = Example("x", "mpd-dev", "q", ("c",), ("kc",), frozenset(), {})
    ctx = _ctx(store, {"q": np.array([1, 0, 0], "float32")})
    # text: a 1.0, d 0.7, b 0.6 (c is a seed, excluded); centroid = c = [0,1,0]
    # fused 0.8*text + 0.2*cent: a 0.80, b 0.64, d 0.56  -> a, b, d (text alone gives a, d, b)
    out = baselines.deployed_fusion([e], store, {"k_out": 3}, ctx)
    assert out == {"x": [0, 1, 3]}
    # candidate_k=2 keeps only the top-2 text candidates (a, d), as the deployed shortlist does
    assert baselines.deployed_fusion([e], store, {"k_out": 3, "candidate_k": 2}, ctx) == {"x": [0, 3]}


def test_deployed_fusion_without_text_uses_centroid():
    store = _store4()
    e = Example("x", "mpd-dev", None, ("c",), ("kc",), frozenset(), {})
    out = baselines.deployed_fusion([e], store, {"k_out": 3}, _ctx(store))
    assert out == {"x": [1, 0, 3]}  # centroid [0,1,0]: b 0.8, a 0, d 0 (tie -> lower row)


def test_clap_text_and_seed_centroid_exclude_seeds():
    store = _store4()
    e = Example("x", "mpd-dev", "q", ("a",), ("ka",), frozenset(), {})
    ctx = _ctx(store, {"q": np.array([1, 0, 0], "float32")})
    assert baselines.clap_text([e], store, {"k_out": 3}, ctx) == {"x": [3, 1, 2]}
    assert baselines.seed_centroid([e], store, {"k_out": 3}, ctx) == {"x": [3, 1, 2]}


# ---- RunContext.seed_vectors (ruling 2) -------------------------------------------------

def _seed_store():
    ids = ["a", "b", "c"]
    vecs = _unit(np.eye(3, 6) + 0.01)
    return CatalogStore(ids, vecs, ["k1", "k2", "k2"], np.zeros(3, "int64"), ["", "", ""],
                        {i: n for n, i in enumerate(ids)})


def test_seed_vectors_ytm_direct_first_dedup_by_key():
    store = _seed_store()
    d2, d3, d4 = (_unit(np.arange(6) + i) for i in (2, 3, 4))
    # seed_keys align with seed_video_ids; v1 and v4 are the same recording (k1)
    e = Example("ytm:1", "ytm-test", "p", ("a", "b", "c"), ("k1", "k2", "yt:v3", "k1"), frozenset(),
                {"seed_video_ids": ["v1", "v2", "v3", "v4"]})
    got = _ctx(store, direct={"v2": d2, "v3": d3, "v4": d4}).seed_vectors(e)
    np.testing.assert_allclose(got, np.stack([d4, d2, d3]))
    # without direct vectors: catalog rows (first row per key), then nothing for yt:v3
    got = _ctx(store, direct={}).seed_vectors(e)
    np.testing.assert_allclose(got, store.vectors[[0, 1]])


def test_seed_vectors_mpd_never_loads_direct(monkeypatch):
    store = _seed_store()
    monkeypatch.setattr(rc, "load_direct_seed_vectors", lambda: (_ for _ in ()).throw(AssertionError))
    e = Example("mpd-dev:1:2", "mpd-dev", "p", ("c", "a"), ("k2", "k1"), frozenset(), {"pid": 1})
    got = RunContext(store).seed_vectors(e)
    np.testing.assert_allclose(got, store.vectors[[2, 0]])


def test_context_is_lazy(monkeypatch):
    monkeypatch.setattr(rc, "make_ranker", lambda v: (_ for _ in ()).throw(AssertionError))
    ctx = RunContext(_seed_store())   # constructing must not build a ranker or load CLAP
    assert ctx.rng is not None


# ---- run.py end to end ------------------------------------------------------------------

def _repo(path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "f").write_text("x")
    subprocess.run(["git", "-C", str(path), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-qm", "i"], check=True)
    return path


def _tiny_store():
    rng = np.random.default_rng(0)
    ids = [f"t{i}" for i in range(80)]
    return CatalogStore(ids, _unit(rng.normal(size=(80, 8))), [f"k{i}" for i in range(80)],
                        np.arange(80, dtype="int64"), [f"art{i % 7}" for i in range(80)],
                        {i: n for n, i in enumerate(ids)})


def _examples(split):
    out = []
    for pid in range(4):
        for n in (2, 5):
            seeds = tuple(f"t{pid * 10 + j}" for j in range(n))
            hidden = frozenset(f"k{pid * 10 + j}" for j in range(n, 10))
            out.append(Example(f"{split}:{pid}:{n}", split, f"p{pid}", seeds,
                               tuple("k" + s[1:] for s in seeds), hidden,
                               {"pid": pid, "n_seeds": n, "title": f"p{pid}", "reachable": 3}))
    return out


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "splits" / "v1").mkdir(parents=True)
    for split in ("mpd-dev", "ytm-test", "mpd-test"):
        save_examples(_examples(split), data / "splits" / "v1" / f"{split}.jsonl")
    monkeypatch.setenv("MLIP_DATA", str(data))
    store = _tiny_store()
    monkeypatch.setattr(run_mod, "load_catalog", lambda kind: store)
    monkeypatch.setattr(rc, "make_ranker", NumpyExactIndex)
    (data / "serving" / "index").mkdir(parents=True)
    (data / "serving" / "index" / "catalog.json").write_text(json.dumps(store.ids))
    repo = _repo(tmp_path / "repo")

    def config(**kw):
        cfg = {"name": "t", "method": "experiments.autoresearch.methods.baselines:seed_centroid",
               "split": "mpd-dev", "mode": "seeds", "catalog": "full", "seed": 7, **kw}
        p = tmp_path / f"cfg-{len(list(tmp_path.glob('cfg-*')))}.yaml"
        p.write_text(json.dumps(cfg))   # JSON is valid YAML
        return p
    return {"data": data, "repo": repo, "config": config, "store": store}


def _run(env, cfg_path, *extra):
    return run_mod.main(["--config", str(cfg_path), "--repo", str(env["repo"]), *extra])


def test_run_end_to_end_writes_files_and_one_row(env):
    run = _run(env, env["config"]())
    for name in ("predictions.json", "per_example.json", "metrics.json", "log.txt",
                 "config.json", "provenance.json"):
        assert (run.path / name).exists(), name
    preds, per_ex = run.read_json("predictions.json"), run.read_json("per_example.json")
    assert set(preds) == set(per_ex) and len(preds) == 8
    assert all(len(v) == 50 for v in preds.values())
    assert not set(preds["mpd-dev:0:2"]) & {"k0", "k1"}          # seeds never predicted
    rows = leaderboard.read()
    assert len(rows) == 1
    row = rows[0]
    for f in ("run_id", "name", "method", "mode", "split", "catalog", "config_hash", "sha",
              "split_hash", "catalog_n", "test_touch", "metrics", "runtime_s"):
        assert f in row, f
    assert row["run_id"] == run.run_id and row["test_touch"] is False and row["catalog_n"] == 80
    assert set(row["metrics"]) == {"overall", "n_seeds=2", "n_seeds=5"}
    assert row["metrics"]["overall"]["precision@5"]["lo"] <= row["metrics"]["overall"]["precision@5"]["hi"]
    from autoresearch.provenance import file_hash
    assert row["split_hash"] == file_hash(env["data"] / "splits" / "v1" / "mpd-dev.jsonl")
    assert per_ex["mpd-dev:1:5"]["group"] == "pid:1"


def test_run_is_deterministic(env):
    # distinct names: start_run IDs are second-resolution, so identical configs could collide
    a, b = _run(env, env["config"](name="a")), _run(env, env["config"](name="b"))
    assert a.read_json("per_example.json") == b.read_json("per_example.json")
    assert a.read_json("metrics.json")["aggregate"] == b.read_json("metrics.json")["aggregate"]


def test_run_refuses_ytm_test_without_flag(env):
    cfg = env["config"](split="ytm-test")
    with pytest.raises(SystemExit):
        _run(env, cfg)
    assert leaderboard.read() == [] and not (env["data"] / "autoresearch" / "runs").exists()
    run = _run(env, cfg, "--test")
    assert leaderboard.read()[0]["test_touch"] is True
    assert run.read_json("metrics.json")["test_touch"] is True
    assert "test_touch: true" in (run.path / "log.txt").read_text()


def test_run_refuses_mpd_test_without_flag(env):
    cfg = env["config"](split="mpd-test")
    with pytest.raises(SystemExit):
        _run(env, cfg)
    assert leaderboard.read() == [] and not (env["data"] / "autoresearch" / "runs").exists()
    assert _run(env, cfg, "--test").read_json("metrics.json")["test_touch"] is True
    assert leaderboard.read()[0]["test_touch"] is True


def _noisy(examples, store, cfg, ctx):
    """Stochastic fake: random permutation per example from ctx.rng."""
    draws = baselines.__dict__.setdefault("_draws", [])
    draws.append(int(ctx.rng.integers(1 << 30)))
    return {e.example_id: [int(r) for r in ctx.rng.permutation(len(store.ids))] for e in examples}


def test_stochastic_seeds_are_recorded_and_averaged(env, monkeypatch):
    monkeypatch.setattr(baselines, "noisy", _noisy, raising=False)
    monkeypatch.setattr(baselines, "_draws", [], raising=False)
    cfg = env["config"](method="experiments.autoresearch.methods.baselines:noisy", sampling_seeds=3)
    run = _run(env, cfg)
    metrics = run.read_json("metrics.json")
    assert metrics["sampling_seeds"] == [7, 8, 9]
    # one reseed per sampling seed; the two n_seeds slices (2 then 5) continue the same rng stream
    want_draws = []
    for s in (7, 8, 9):
        rng = np.random.default_rng(s)
        want_draws.append(int(rng.integers(1 << 30)))
        for _ in range(4):
            rng.permutation(80)
        want_draws.append(int(rng.integers(1 << 30)))
    assert baselines._draws == want_draws
    # the average equals the mean of single-seed evaluations (same key and per-seed rng streams)
    from evaluation.examples import load_examples
    exs = load_examples(env["data"] / "splits" / "v1" / "mpd-dev.jsonl")
    key = run_mod.opaque_key(env["data"] / "splits" / "v1" / "mpd-dev.jsonl")
    singles = [run_mod.evaluate(_noisy, exs, env["store"], {"mode": "seeds", "seed": 7}, [s], key=key)[0]
               for s in (7, 8, 9)]
    got = run.read_json("per_example.json")
    for e in exs:
        assert got[e.example_id]["recall@50"] == pytest.approx(
            np.mean([r[e.example_id]["recall@50"] for r in singles]))


def test_method_missing_example_is_rejected(env, monkeypatch):
    monkeypatch.setattr(baselines, "partial", lambda exs, s, c, x: {exs[0].example_id: [0]},
                        raising=False)
    with pytest.raises(ValueError, match="missing"):
        _run(env, env["config"](method="experiments.autoresearch.methods.baselines:partial"))


def test_shipped_configs_load_and_resolve():
    from pathlib import Path
    from autoresearch.provenance import load_config
    paths = sorted(Path("experiments/autoresearch/configs").glob("*.yaml"))
    assert len(paths) >= 5
    for p in paths:
        cfg = load_config(p)
        assert callable(run_mod.resolve_method(cfg["method"])) and cfg["mode"] in ("prompt", "seeds", "both")


def test_baselines_gpu_matches_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from retrieval.gpu_rank import GpuExactIndex
    store, exs = _tiny_store(), _examples("mpd-dev")
    texts = {f"p{i}": _unit(np.random.default_rng(i).normal(size=8)) for i in range(4)}
    out = {}
    for name, cls in (("cpu", NumpyExactIndex), ("gpu", GpuExactIndex)):
        monkeypatch.setattr(rc, "make_ranker", cls)
        ctx = _ctx(store, texts)
        out[name] = [f(exs, store, {}, ctx) for f in
                     (baselines.clap_text, baselines.seed_centroid, baselines.deployed_fusion)]
    assert out["cpu"] == out["gpu"]



# ---- mode masking (fix 1) ---------------------------------------------------------------

def _spy(seen):
    def fn(exs, store, cfg, ctx):
        seen.extend(exs)
        return {e.example_id: list(range(60)) for e in exs}
    return fn


def test_seeds_mode_method_sees_no_prompt_or_labels(env, monkeypatch):
    seen = []
    monkeypatch.setattr(baselines, "spy", _spy(seen), raising=False)
    _run(env, env["config"](method="experiments.autoresearch.methods.baselines:spy", mode="seeds"))
    assert len(seen) == 8 and all(e.seed_ids and e.seed_keys for e in seen)
    assert all(e.prompt is None and not e.hidden_keys for e in seen)
    assert all(set(e.meta) == {"n_seeds"} for e in seen)       # no pid, title (= prompt) or labels


def test_prompt_mode_method_sees_no_seeds_but_scorer_drops_them(env, monkeypatch):
    seen = []
    monkeypatch.setattr(baselines, "spy", _spy(seen), raising=False)
    run = _run(env, env["config"](method="experiments.autoresearch.methods.baselines:spy", mode="prompt"))
    assert all(e.prompt and e.seed_ids == () and e.seed_keys == () and not e.hidden_keys for e in seen)
    preds = run.read_json("predictions.json")["mpd-dev:0:5"]
    assert len(preds) == 50 and not set(preds) & {f"k{j}" for j in range(5)}


def test_mask_inputs_ytm_meta():
    e = Example("ytm:1", "ytm-test", "p", ("a",), ("k1", "yt:v2"), frozenset({"h"}),
                {"n_seeds": 5, "source_example_id": 1, "seed_video_ids": ["v1", "v2"], "reachable": 1,
                 "video_ids": {"seeds": ["v1", "v2"], "hidden": ["v9"]}})
    p = mask_inputs(e, "prompt")
    assert p.prompt == "p" and p.seed_ids == () and p.seed_keys == () and not p.hidden_keys
    assert p.meta == {"n_seeds": 5}
    s = mask_inputs(e, "seeds")
    assert s.prompt is None and s.seed_keys == e.seed_keys and s.meta["seed_video_ids"] == ["v1", "v2"]
    b = mask_inputs(e, "both")
    assert b.prompt == "p" and b.seed_ids == ("a",) and "video_ids" not in b.meta
    assert {mask_inputs(e, m).split for m in ("prompt", "seeds", "both")} == {""}   # no held-out tell


def test_deployed_fusion_seeds_mode_is_centroid_only_without_clap():
    store = _store4()
    e = Example("x", "mpd-dev", "q", ("c",), ("kc",), frozenset(), {})
    both = _ctx(store, {"q": np.array([1, 0, 0], "float32")})
    assert baselines.deployed_fusion([mask_inputs(e, "both")], store, {"k_out": 3}, both) == {"x": [0, 1, 3]}
    no_clap = RunContext(store, encode_text=lambda ts: (_ for _ in ()).throw(AssertionError("CLAP")),
                         direct_seeds={})
    out = baselines.deployed_fusion([mask_inputs(e, "seeds")], store, {"k_out": 3}, no_clap)
    assert out == {"x": [1, 0, 3]}


# ---- test-split gate (fix 4) ------------------------------------------------------------

def test_test_gate_catches_relative_paths_symlinks_and_copies(env):
    import shutil
    v1 = env["data"] / "splits" / "v1"
    (v1 / "alias.jsonl").symlink_to(v1 / "ytm-test.jsonl")
    shutil.copy(v1 / "ytm-test.jsonl", v1 / "copy.jsonl")
    for split in ("../v1/ytm-test", "alias", "copy"):
        with pytest.raises(SystemExit):
            _run(env, env["config"](split=split))
    assert leaderboard.read() == []
    assert _run(env, env["config"](split="alias"), "--test").read_json("metrics.json")["test_touch"] is True


# ---- final-review fixes -----------------------------------------------------------------

def test_row_and_metrics_carry_dirty_and_catalog_hash(env):
    from autoresearch.provenance import file_hash
    run = _run(env, env["config"]())
    want = file_hash(env["data"] / "serving" / "index" / "catalog.json")
    row = leaderboard.read()[0]
    assert row["dirty"] is False and row["catalog_hash"] == want
    m = run.read_json("metrics.json")
    assert m["dirty"] is False and m["catalog_hash"] == want
    (env["repo"] / "f").write_text("changed")
    run = _run(env, env["config"](name="d"), "--allow-dirty")
    assert leaderboard.read()[1]["dirty"] is True and run.read_json("metrics.json")["dirty"] is True


def test_sub_catalog_hash_is_mpd_sub_file(env, monkeypatch):
    from autoresearch.provenance import file_hash
    sub = env["data"] / "splits" / "v1" / "mpd-sub.json"
    sub.write_text(json.dumps(env["store"].ids[:40]))
    _run(env, env["config"](catalog="sub"))
    assert leaderboard.read()[0]["catalog_hash"] == file_hash(sub)


def test_pool_catalog_refused(env):
    with pytest.raises(SystemExit, match="parity"):
        _run(env, env["config"](catalog="pool"))
    assert leaderboard.read() == []


def test_sampling_seeds_cli_flag_removed(env):
    with pytest.raises(SystemExit):
        _run(env, env["config"](), "--sampling-seeds", "3")


def test_each_sampling_seed_reseeds_numpy_and_torch(env, monkeypatch):
    torch = pytest.importorskip("torch")
    seen = []

    def method(exs, store, cfg, ctx):
        seen.append((int(np.random.randint(1 << 30)), int(torch.randint(1 << 30, (1,)))))
        return {e.example_id: list(range(60)) for e in exs}
    monkeypatch.setattr(baselines, "rs", method, raising=False)
    _run(env, env["config"](method="experiments.autoresearch.methods.baselines:rs", sampling_seeds=2))
    want = []
    for s in (7, 8):
        np.random.seed(s); torch.manual_seed(s)
        want.append((int(np.random.randint(1 << 30)), int(torch.randint(1 << 30, (1,)))))
    assert seen[::2] == want and len(seen) == 4   # reseeded once per sampling seed, not per slice


def test_test_touch_logged_before_method_runs(env, monkeypatch):
    def boom(exs, store, cfg, ctx):
        raise RuntimeError("method crashed")
    monkeypatch.setattr(baselines, "boom", boom, raising=False)
    cfg = env["config"](split="ytm-test", method="experiments.autoresearch.methods.baselines:boom")
    with pytest.raises(RuntimeError, match="crashed"):
        _run(env, cfg, "--test")
    touches = leaderboard.read_test_touches()
    assert len(touches) == 1 and touches[0]["split"] == "ytm-test" and leaderboard.read() == []


def test_direct_seed_vectors_scoped_to_run_inputs(monkeypatch):
    """A hidden song's (or another split's) direct vector is never reachable from ctx."""
    store = _tiny_store()
    vec = lambda i: _unit(np.eye(8)[i % 8] + 0.1)
    pool = {"s1": vec(1), "s2": vec(2), "hidden9": vec(3), "other": vec(4)}
    monkeypatch.setattr(rc, "load_direct_seed_vectors", lambda: dict(pool))
    ex = Example("ytm:1", "ytm-test", "p", (), ("k1", "k2"), frozenset({"yt:hidden9"}),
                 {"n_seeds": 2, "seed_video_ids": ["s1", "s2"],
                  "video_ids": {"seeds": ["s1", "s2"], "hidden": ["hidden9"]}})
    grabbed = []

    def spy(exs, store, cfg, ctx):
        for e in exs:
            ctx.seed_vectors(e)
        grabbed.append(ctx)
        return {e.example_id: list(range(60)) for e in exs}
    run_mod.evaluate(spy, [ex], store, {"mode": "seeds", "seed": 0}, [0], key="k")
    ctx = grabbed[0]
    assert set(ctx._direct()) == {"s1", "s2"}
    flat = [v for v in vars(ctx).values() if isinstance(v, dict)]
    assert all("hidden9" not in d and "other" not in d for d in flat)
    grabbed.clear()
    run_mod.evaluate(spy, [ex], store, {"mode": "prompt", "seed": 0}, [0], key="k")
    assert grabbed[0]._direct() == {}


def test_full_plus_pool_catalog_accepted(env):
    run = _run(env, env["config"](catalog="full+pool"))
    assert run.read_json("metrics.json")["catalog_n"] == len(env["store"].ids)
    assert leaderboard.read()[0]["catalog"] == "full+pool"


def test_full_plus_pool_on_dev_logs_a_touch(env):
    """full+pool keys pool rows with ytm-test metadata (held-out songs): any split logs a touch."""
    _run(env, env["config"](catalog="full+pool", name="pooled"))
    touches = leaderboard.read_test_touches()
    assert len(touches) == 1
    t = touches[0]
    assert (t["name"], t["split"], t["reason"]) == ("pooled", "mpd-dev", "full+pool reads ytm-test metadata")
    assert leaderboard.read()[0]["test_touch"] is False


def test_full_catalog_on_dev_logs_no_touch(env):
    _run(env, env["config"]())
    assert leaderboard.read_test_touches() == []


def test_full_plus_pool_on_ytm_test_logs_one_touch(env):
    _run(env, env["config"](catalog="full+pool", split="ytm-test"), "--test")
    assert len(leaderboard.read_test_touches()) == 1
