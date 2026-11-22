"""evaluate(): per-n_seeds slicing, opaque ids and the sibling-leak guard."""
import pytest

import evaluation.run as run_mod
from evaluation.examples import Example
from evaluation.tests.test_run import _examples, _tiny_store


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
    run_mod.evaluate(_recording(calls), exs, store, {"mode": "prompt", "seed": 7}, [7])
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
        by_id = {run_mod.opaque_id(o.example_id, 7): o for o in exs}
        gs = [group_of(by_id[e.example_id]) for e in call]
        assert len(set(gs)) == len(gs)


def test_opaque_id_deterministic_and_salted():
    a = run_mod.opaque_id("mpd-dev:3:5", 7)
    assert a == run_mod.opaque_id("mpd-dev:3:5", 7) and a != run_mod.opaque_id("mpd-dev:3:5", 8)
    assert a.startswith("x") and len(a) == 17


def test_outputs_round_trip_to_original_examples():
    store, exs = _tiny_store(), _examples("mpd-dev")
    # fixed row per ORIGINAL example, delivered under its opaque id; row i lands in the hidden set of example i
    rows = {run_mod.opaque_id(e.example_id, 7): [int(sorted(e.hidden_keys)[0][1:])] + list(range(60))
            for e in exs}
    per, preds = run_mod.evaluate(_recording([], rows), exs, store, {"mode": "seeds", "seed": 7}, [7])
    assert set(per) == {e.example_id for e in exs}
    for e in exs:   # the hit ranks first only if the output was mapped back to the right original
        assert preds[e.example_id][0] == sorted(e.hidden_keys)[0]
        assert per[e.example_id]["hit_rate@5"] == 1.0
    wrong = {k: v for k, v in zip(rows, list(rows.values())[1:] + list(rows.values())[:1])}
    per2, _ = run_mod.evaluate(_recording([], wrong), exs, store, {"mode": "seeds", "seed": 7}, [7])
    assert any(per2[e.example_id]["hit_rate@5"] == 0.0 for e in exs)


def test_duplicate_group_in_slice_raises():
    store = _tiny_store()
    a = Example("a", "mpd-dev", "p", (), (), frozenset(), {"pid": 1, "n_seeds": 5})
    b = Example("b", "mpd-dev", "p", (), (), frozenset(), {"pid": 1, "n_seeds": 5})
    with pytest.raises(ValueError, match="one group"):
        run_mod.evaluate(_recording([]), [a, b], store, {"mode": "prompt", "seed": 7}, [7])


def test_unknown_output_id_rejected():
    store, exs = _tiny_store(), _examples("mpd-dev")[:2]
    bad = lambda e, s, c, x: {"mpd-dev:0:2": [0]}
    with pytest.raises(ValueError, match="unknown"):
        run_mod.evaluate(bad, exs, store, {"mode": "seeds", "seed": 7}, [7])
