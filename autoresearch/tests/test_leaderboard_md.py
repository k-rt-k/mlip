from experiments.autoresearch import leaderboard_md as md


def _row(name, p5, mode="seeds", test=False, dirty=False, split_hash="s", catalog_hash="c", split="mpd-dev",
         catalog="full", run_id=None):
    m = {k: {"mean": 0.1, "lo": 0.05, "hi": 0.2} for k in md.COLUMNS}
    m["precision@5"] = {"mean": p5, "lo": p5 - 0.01, "hi": p5 + 0.01}
    return {"run_id": run_id or name, "name": name, "mode": mode, "split": split, "catalog": catalog,
            "test_touch": test, "dirty": dirty, "split_hash": split_hash, "catalog_hash": catalog_hash,
            "metrics": {"overall": {**m, "guardrail_n": 3}}}


CURRENT = lambda split, catalog: ("s", "c")


def test_best_row_per_group_and_test_touch_count():
    rows = [_row("a", 0.1), _row("b", 0.3), _row("rerun:b", 0.9), _row("c", 0.2, mode="prompt", test=True)]
    out = md.render(rows, current=CURRENT)
    assert "| b |" in out and "| a |" not in out and "rerun:b" not in out and "| c |" in out
    assert "0.3000 [0.2900, 0.3100]" in out
    assert "Test touches logged: 1" in out


def test_dirty_and_stale_rows_excluded_and_counted():
    rows = [_row("good", 0.1), _row("dirty", 0.9, dirty=True), _row("oldsplit", 0.8, split_hash="x"),
            _row("oldcat", 0.7, catalog_hash="y"), _row("nohash", 0.6, catalog_hash=None)]
    out = md.render(rows, current=CURRENT)
    assert "| good |" in out and all(f"| {n} |" not in out for n in ("dirty", "oldsplit", "oldcat", "nohash"))
    assert "Dirty rows excluded: 1" in out and "Stale rows excluded (split/catalog hash): 3" in out


def test_test_touches_counted_from_log_and_rows_without_double_counting():
    rows = [_row("t1", 0.1, test=True)]
    touches = [{"run_id": "t1"}, {"run_id": "crashed"}]
    assert "Test touches logged: 2" in md.render(rows, touches=touches, current=CURRENT)


def test_render_tolerates_touch_without_run_id():
    touches = [{"event": "test_touch", "name": "x", "split": "ytm-test", "time": "t1"},
               {"event": "test_touch", "name": "x", "split": "ytm-test", "time": "t2"}]
    assert "Test touches logged: 2" in md.render([], touches)


def _section(out, title):
    """Text from `title` to the next '## ' heading."""
    rest = out.split(title, 1)[1]
    return rest.split("\n## ", 1)[0]


def test_best_selection_only_on_dev_and_final_held_out_table():
    rows = [_row("dev-a", 0.1), _row("final-x", 0.2, split="ytm-test", test=True, run_id="r1"),
            _row("final-x", 0.25, split="ytm-test", test=True, run_id="r2"),          # latest wins
            _row("final-y", 0.05, split="ytm-test", test=True),                       # not best, still listed
            _row("final-z", 0.9, split="ytm-test", test=True, dirty=True),            # dirty: excluded
            _row("temporal-q", 0.5, split="ytm-test", test=True),                     # not final-: not listed
            _row("final-m", 0.3, split="mpd-test", test=True)]
    out = md.render(rows, current=CURRENT)
    best = _section(out, "## Best on development splits")
    assert "| dev-a |" in best and "final-" not in best and "temporal-q" not in best
    final = _section(out, "## Final held-out evaluation")
    assert final.count("| final-x |") == 1 and "0.2500 [" in final and "0.2000 [" not in final
    assert "| final-y |" in final and "| final-m |" in final
    assert "final-z" not in final and "temporal-q" not in final and "dev-a" not in final


def test_full_plus_pool_rows_marked_answer_enriched():
    rows = [_row("final-p", 0.1, split="ytm-test", test=True, catalog="full+pool"),
            _row("dev-p", 0.1, catalog="full+pool")]
    out = md.render(rows, current=CURRENT)
    assert out.count("| full+pool (answer-enriched catalog) |") == 2
    assert "upper bound" in out


def test_warns_when_catalog_hash_unavailable_for_catalog_with_rows():
    import pytest
    with pytest.warns(UserWarning, match="catalog_hash"):
        out = md.render([_row("x", 0.1, catalog="full+pool")], current=lambda s, c: ("s", None))
    assert "| x |" not in out
