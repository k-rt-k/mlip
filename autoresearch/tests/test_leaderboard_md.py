from experiments.autoresearch import leaderboard_md as md


def _row(name, p5, mode="seeds", test=False, dirty=False, split_hash="s", catalog_hash="c"):
    m = {k: {"mean": 0.1, "lo": 0.05, "hi": 0.2} for k in md.COLUMNS}
    m["precision@5"] = {"mean": p5, "lo": p5 - 0.01, "hi": p5 + 0.01}
    return {"run_id": name, "name": name, "mode": mode, "split": "mpd-dev", "catalog": "full",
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
