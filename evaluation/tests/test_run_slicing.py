"""evaluate(): per-n_seeds slicing, opaque ids and the sibling-leak guard."""
import pytest

import evaluation.run as run_mod
from evaluation.examples import Example
from evaluation.tests.test_run import _examples, _tiny_store

KEY = "k" * 64


# ---- sibling-leak closure: slicing and opaque ids ---------------------------------------

def _ytm_examples():
    """5- and 20-seed examples of two source playlists plus a prompt-only example of one."""
    out = []
    for src in (1, 2):
        for n in (5, 20):
            out.append(Example(f"ytm:{src}-{n}", "ytm-test", f"p{src}", (), (), frozenset({f"h{src}{n}"}),
                               {"n_seeds": n, "source_example_id": src}))
    out.append(Example("ytm-prompt:1", "ytm-test", "p1", (), (), frozenset({"h1"}), {"source_example_id": 1}))
    return out


def _recording(calls, rows=None):
    def fn(exs, store, cfg, ctx):
        calls.append(list(exs))
        return {e.example_id: (rows or {}).get(e.example_id, list(range(60))) for e in exs}
    return fn


def test_evaluate_one_example_per_group_per_call_and_no_pid_visible():
    from evaluation.scoring import group_of
    store, calls = _tiny_store(), []
    exs = _examples("mpd-dev") + _ytm_examples()
    run_mod.evaluate(_recording(calls), exs, store, {"mode": "prompt", "seed": 7}, [7], key=KEY)
    assert len(calls) == 4   # n_seeds 2, 5, 20, and the prompt-only slice
    orig = {e.example_id: e for e in exs}
    n_seen = 0
    for call in calls:
        assert len({e.meta.get("n_seeds") for e in call}) == 1
        for e in call:
            assert not {"pid", "source_example_id"} & set(e.meta)
            assert e.example_id not in orig and "mpd-dev" not in e.example_id and ":" not in e.example_id
            n_seen += 1
    assert n_seen == len(exs)
    for call in calls:   # opaque ids carry no group information either: groups come from the originals
        by_id = {run_mod.opaque_id(o.example_id, KEY): o for o in exs}
        gs = [group_of(by_id[e.example_id]) for e in call]
        assert len(set(gs)) == len(gs)


def test_opaque_id_deterministic_and_salted():
    a = run_mod.opaque_id("mpd-dev:3:5", KEY)
    assert a == run_mod.opaque_id("mpd-dev:3:5", KEY) and a != run_mod.opaque_id("mpd-dev:3:5", "j" * 64)
    assert a.startswith("x") and len(a) == 17


def test_outputs_round_trip_to_original_examples():
    store, exs = _tiny_store(), _examples("mpd-dev")
    # fixed row per ORIGINAL example, delivered under its opaque id; row i lands in the hidden set of example i
    rows = {run_mod.opaque_id(e.example_id, KEY): [int(sorted(e.hidden_keys)[0][1:])] + list(range(60))
            for e in exs}
    per, preds = run_mod.evaluate(_recording([], rows), exs, store, {"mode": "seeds", "seed": 7}, [7], key=KEY)
    assert set(per) == {e.example_id for e in exs}
    for e in exs:   # the hit ranks first only if the output was mapped back to the right original
        assert preds[e.example_id][0] == sorted(e.hidden_keys)[0]
        assert per[e.example_id]["hit_rate@5"] == 1.0
    wrong = {k: v for k, v in zip(rows, list(rows.values())[1:] + list(rows.values())[:1])}
    per2, _ = run_mod.evaluate(_recording([], wrong), exs, store, {"mode": "seeds", "seed": 7}, [7], key=KEY)
    assert any(per2[e.example_id]["hit_rate@5"] == 0.0 for e in exs)


def test_duplicate_group_in_slice_raises():
    store = _tiny_store()
    a = Example("a", "mpd-dev", "p", (), (), frozenset(), {"pid": 1, "n_seeds": 5})
    b = Example("b", "mpd-dev", "p", (), (), frozenset(), {"pid": 1, "n_seeds": 5})
    with pytest.raises(ValueError, match="one group"):
        run_mod.evaluate(_recording([]), [a, b], store, {"mode": "prompt", "seed": 7}, [7], key=KEY)


def test_unknown_output_id_rejected():
    store, exs = _tiny_store(), _examples("mpd-dev")[:2]
    bad = lambda e, s, c, x: {"mpd-dev:0:2": [0]}
    with pytest.raises(ValueError, match="unknown"):
        run_mod.evaluate(bad, exs, store, {"mode": "seeds", "seed": 7}, [7], key=KEY)


def test_ids_not_derivable_from_cfg_seed():
    """A method sees cfg (incl. seed) but must not be able to recompute ids from it."""
    store, calls, exs = _tiny_store(), [], _examples("mpd-dev")
    cfg = {"mode": "seeds", "seed": 7}
    run_mod.evaluate(_recording(calls), exs, store, cfg, [7], key=KEY)
    seen = {e.example_id for c in calls for e in c}
    for guess in (str(cfg["seed"]), b"", ""):
        assert not seen & {run_mod.opaque_id(e.example_id, guess) for e in exs}


def test_slices_ordered_by_opaque_id():
    calls = []
    run_mod.evaluate(_recording(calls), _examples("mpd-dev"), _tiny_store(), {"mode": "seeds", "seed": 7},
                     [7], key=KEY)
    for c in calls:
        assert [e.example_id for e in c] == sorted(e.example_id for e in c)


def test_slice_context_exposes_only_own_seed_videos():
    store = _tiny_store()
    exs = [Example(f"ytm:1-{n}", "ytm-test", "p", ("t0",), ("k0",), frozenset({f"h{n}"}),
                   {"n_seeds": n, "source_example_id": 1,
                    "seed_video_ids": [f"s{n}-{i}" for i in range(n)]}) for n in (5, 20)]
    seen = []

    def method(masked, st, cfg, ctx):
        seen.append((masked[0].meta["n_seeds"], ctx.allowed_video_ids))
        return {m.example_id: list(range(60)) for m in masked}
    run_mod.evaluate(method, exs, store, {"mode": "seeds", "seed": 7}, [7, 8], key=KEY)
    assert len(seen) == 4
    for n, allowed in seen:
        assert allowed == {f"s{n}-{i}" for i in range(n)}


def test_slice_contexts_share_ranker_and_encoder():
    store, exs = _tiny_store(), _examples("mpd-dev")
    built = []

    class Ctx(run_mod.RunContext):
        pass

    def method(masked, st, cfg, ctx):
        if ctx.encode_text is None:
            ctx.encode_text = lambda ts: None
        if ctx._ranker is None:
            ctx._ranker = object()
        built.append((ctx.encode_text, ctx._ranker))
        return {m.example_id: list(range(60)) for m in masked}
    run_mod.evaluate(method, exs, store, {"mode": "seeds", "seed": 7}, [7], key=KEY, context=Ctx)
    assert built[1][0] is built[0][0]
    assert built[1][1] is built[0][1]   # second slice reuses the first slice's ranker


def test_duplicate_original_ids_raise():
    store = _tiny_store()
    a = Example("a", "mpd-dev", "p", (), (), frozenset(), {"pid": 1, "n_seeds": 5})
    b = Example("a", "mpd-dev", "p", (), (), frozenset(), {"pid": 2, "n_seeds": 20})
    with pytest.raises(ValueError, match="duplicate"):
        run_mod.evaluate(_recording([]), [a, b], store, {"mode": "prompt", "seed": 7}, [7], key=KEY)


def test_opaque_id_collision_raises(monkeypatch):
    monkeypatch.setattr(run_mod, "opaque_id", lambda eid, key: "x0")
    with pytest.raises(ValueError, match="collision"):
        run_mod.evaluate(_recording([]), _examples("mpd-dev"), _tiny_store(),
                         {"mode": "seeds", "seed": 7}, [7], key=KEY)


def test_ids_not_derivable_from_published_split_hash(env_path=None):
    import hashlib
    from autoresearch.provenance import file_hash
    from evaluation.examples import save_examples
    import tempfile, pathlib
    exs = _examples("mpd-dev")
    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / "s.jsonl"
        published = save_examples(exs, f)
        assert published == file_hash(f) == hashlib.sha256(f.read_bytes()).hexdigest()
        key = run_mod.opaque_key(f)
    calls = []
    run_mod.evaluate(_recording(calls), exs, _tiny_store(), {"mode": "seeds", "seed": 7}, [7], key=key)
    seen = {e.example_id for c in calls for e in c}
    assert not seen & {run_mod.opaque_id(e.example_id, published) for e in exs}
