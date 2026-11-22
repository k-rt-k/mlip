from experiments.autoresearch import leaderboard_md as md


def _row(name, p5, mode="seeds", test=False):
    m = {k: {"mean": 0.1, "lo": 0.05, "hi": 0.2} for k in md.COLUMNS}
    m["precision@5"] = {"mean": p5, "lo": p5 - 0.01, "hi": p5 + 0.01}
    return {"run_id": name, "name": name, "mode": mode, "split": "mpd-dev", "catalog": "full",
            "test_touch": test, "metrics": {"overall": {**m, "guardrail_n": 3}}}


def test_best_row_per_group_and_test_touch_count():
    rows = [_row("a", 0.1), _row("b", 0.3), _row("rerun:b", 0.9), _row("c", 0.2, mode="prompt", test=True)]
    out = md.render(rows)
    assert "| b |" in out and "| a |" not in out and "rerun:b" not in out and "| c |" in out
    assert "0.3000 [0.2900, 0.3100]" in out
    assert "Test touches logged: 1" in out
