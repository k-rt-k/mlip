"""Field-study results use participants, not offers, as comparison units."""

import pytest

from evaluation_app.results import analyze


def export_fixture():
    return {
        "sessions": [
            {"id": "live", "rehearsal": 0, "setup": "paired", "arms": ["retrieval", "llm"],
             "started_at": "2026-11-19T00:00:00+00:00", "finished_at": "2026-11-19T00:05:00+00:00",
             "rating": 4, "comments": None},
            {"id": "practice", "rehearsal": 1, "setup": "paired", "arms": ["retrieval", "playlist_search"],
             "started_at": "2026-11-19T00:00:00+00:00", "finished_at": "2026-11-19T00:01:00+00:00",
             "rating": None, "comments": None},
            {"id": "unfinished", "rehearsal": 0, "setup": "paired", "arms": ["llm", "retrieval"],
             "started_at": "2026-11-19T00:00:00+00:00", "finished_at": None,
             "rating": None, "comments": None},
        ],
        "playlist": [
            {"session_id": "live", "recording": "same"},
            {"session_id": "live", "recording": "r3"},
        ],
        "rounds": [
            {"id": 1, "session_id": "live", "status": "complete", "mode": "text_only", "seed_count": 0},
            {"id": 2, "session_id": "live", "status": "complete", "mode": "text_and_playlist", "seed_count": 1},
            {"id": 3, "session_id": "practice", "status": "complete", "mode": "text_only", "seed_count": 0},
        ],
        "panels": [
            {"round_id": 1, "position": 0, "arm": "retrieval", "status": "ok", "elapsed_ms": 100},
            {"round_id": 1, "position": 1, "arm": "llm", "status": "ok", "elapsed_ms": 200},
            {"round_id": 2, "position": 0, "arm": "retrieval", "status": "ok", "elapsed_ms": 110},
            {"round_id": 2, "position": 1, "arm": "llm", "status": "unavailable", "elapsed_ms": 45000},
            {"round_id": 3, "position": 0, "arm": "retrieval", "status": "ok", "elapsed_ms": 100},
            {"round_id": 3, "position": 1, "arm": "playlist_search", "status": "ok", "elapsed_ms": 200},
        ],
        "offers": [
            {"round_id": 1, "position": 0, "rank": 1, "recording": "same", "decision": "keep", "play_clicks": 1},
            {"round_id": 1, "position": 0, "rank": 2, "recording": "r2", "decision": None, "play_clicks": 0},
            {"round_id": 1, "position": 1, "rank": 1, "recording": "same", "decision": "keep", "play_clicks": 0},
            {"round_id": 1, "position": 1, "rank": 2, "recording": "b2", "decision": "reject", "play_clicks": 1},
            {"round_id": 2, "position": 0, "rank": 1, "recording": "r3", "decision": "keep", "play_clicks": 0},
            {"round_id": 3, "position": 0, "rank": 1, "recording": "r4", "decision": None, "play_clicks": 0},
            {"round_id": 3, "position": 1, "rank": 1, "recording": "b4", "decision": None, "play_clicks": 0},
        ],
        "checkpoints": [{"session_id": "live", "round_id": 1, "rating": 3}],
        "participant_arm_summary": [],
    }


def test_paired_metric_uses_only_shared_eligible_rounds():
    result = analyze(export_fixture())
    assert result["screening"] == {"sessions": 3, "included": 1, "other_cohort": 1,
                                    "manual": 0, "incomplete": 1, "no_paired_rounds": 0,
                                    "no_rounds_both_arms": 0}
    row = result["participants"][0]
    assert row["paired_rounds"] == 1
    assert row["treatment_stats"]["shown"] == row["baseline_stats"]["shown"] == 2
    assert row["treatment_stats"]["kept"] == row["baseline_stats"]["kept"] == 1
    assert row["treatment_stats"]["undecided"] == row["baseline_stats"]["rejected"] == 1
    assert row["delta_keep_rate"] == 0
    assert row["overlap_recordings"] == 1
    assert row["all_rounds"]["retrieval"]["shown"] == 3
    assert row["all_rounds"]["llm"]["unavailable_panels"] == 1
    assert row["round_five_rating"] == 3
    assert row["duration_seconds"] == 300
    assert row["final_playlist_size"] == 2
    assert row["mode_results"]["text_only"]["treatment"]["shown"] == 2
    assert row["mode_results"]["text_and_playlist"]["paired_rounds"] == 0
    assert result["by_design"]["retrieval vs llm"]["participants"] == 1
    assert row["design"] == "retrieval vs llm" and row["treatment"] == "retrieval" and row["baseline"] == "llm"
    assert result["by_design"]["retrieval vs llm"]["mean_treatment_keep_rate"] == 0.5
    assert result["by_design"]["retrieval vs llm"]["mean_baseline_keep_rate"] == 0.5


def test_rehearsal_is_explicit_cohort():
    result = analyze(export_fixture(), cohort="rehearsal")
    assert [row["session_id"] for row in result["participants"]] == ["practice"]
    assert result["by_design"]["retrieval vs playlist_search"]["participants"] == 1


def test_session_with_no_eligible_comparison_is_screened_out():
    data = export_fixture()
    data["offers"] = [row for row in data["offers"] if row["round_id"] != 1]
    result = analyze(data)
    assert result["screening"]["included"] == 0
    assert result["screening"]["no_paired_rounds"] == 1
    assert result["by_design"] == {}


def test_invalid_panel_arm_is_rejected():
    data = export_fixture()
    data["panels"][0]["arm"] = "playlist_search"
    with pytest.raises(ValueError, match="panel arm"):
        analyze(data)


def stack_data():
    data = export_fixture()
    data["sessions"][0]["arms"] = ["stack", "retrieval"]
    data["panels"][0]["arm"], data["panels"][1]["arm"] = "stack", "retrieval"
    data["panels"][2]["arm"], data["panels"][3]["arm"] = "stack", "retrieval"
    return data


def test_stack_vs_retrieval_session_is_analysed():
    result = analyze(stack_data())
    row = result["participants"][0]
    assert (row["treatment"], row["control"], row["baseline"]) == ("stack", "retrieval", "retrieval")
    assert row["design"] == "stack vs retrieval"
    assert result["by_design"]["stack vs retrieval"]["participants"] == 1
    assert "mean_treatment_keep_rate" in result["by_design"]["stack vs retrieval"]


def test_reversed_stack_pair_still_has_stack_as_treatment():
    data = stack_data()
    data["sessions"][0]["arms"] = ["retrieval", "stack"]
    data["panels"][0]["arm"], data["panels"][1]["arm"] = "retrieval", "stack"
    data["panels"][2]["arm"], data["panels"][3]["arm"] = "retrieval", "stack"
    assert analyze(data)["participants"][0]["treatment"] == "stack"


def test_designs_are_never_pooled(tmp_path):
    data = export_fixture()
    data["sessions"].append({**data["sessions"][0], "id": "second", "arms": ["stack", "retrieval"]})
    data["rounds"].append({"id": 9, "session_id": "second", "status": "complete", "mode": "text_only", "seed_count": 0})
    data["panels"] += [
        {"round_id": 9, "position": 0, "arm": "stack", "status": "ok", "elapsed_ms": 1},
        {"round_id": 9, "position": 1, "arm": "retrieval", "status": "ok", "elapsed_ms": 1},
    ]
    data["offers"] += [
        {"round_id": 9, "position": 0, "rank": 1, "recording": "x", "decision": "keep", "play_clicks": 0},
        {"round_id": 9, "position": 1, "rank": 1, "recording": "y", "decision": "reject", "play_clicks": 0},
    ]
    result = analyze(data)
    assert set(result["by_design"]) == {"retrieval vs llm", "stack vs retrieval"}
    assert all(s["participants"] == 1 for s in result["by_design"].values())


def _with_session(data, session_id, arms, round_id, mode="text_only"):
    """Append a finished paired session with one round where both panels showed one song."""
    data["sessions"].append({**data["sessions"][0], "id": session_id, "arms": arms})
    data["rounds"].append({"id": round_id, "session_id": session_id, "status": "complete", "mode": mode,
                           "seed_count": 0})
    for position, (arm, decision) in enumerate(zip(arms, ("keep", "reject"))):
        data["panels"].append({"round_id": round_id, "position": position, "arm": arm, "status": "ok",
                               "elapsed_ms": 1})
        data["offers"].append({"round_id": round_id, "position": position, "rank": 1,
                               "recording": f"{session_id}-{arm}", "decision": decision, "play_clicks": 0})
    return data


@pytest.mark.parametrize("arms, control", [(["clap_plus", "llm"], "llm"),
                                           (["playlist_search", "clap_plus"], "playlist_search"),
                                           (["stack", "clap_plus"], "stack"),
                                           (["retrieval", "clap_plus"], "retrieval")])
def test_clap_plus_is_a_treatment_arm(arms, control):
    row = next(r for r in analyze(_with_session(export_fixture(), "cp", arms, 9))["participants"]
               if r["session_id"] == "cp")
    assert (row["treatment"], row["control"], row["design"]) == ("clap_plus", control, f"clap_plus vs {control}")


def test_clap_plus_designs_are_never_pooled_with_pilot_one():
    data = _with_session(_with_session(export_fixture(), "a", ["clap_plus", "llm"], 9),
                         "b", ["llm", "clap_plus"], 10)
    data = _with_session(data, "c", ["clap_plus", "playlist_search"], 11)
    result = analyze(data)
    assert set(result["by_design"]) == {"retrieval vs llm", "clap_plus vs llm", "clap_plus vs playlist_search"}
    assert result["by_design"]["clap_plus vs llm"]["participants"] == 2
    assert result["by_design"]["retrieval vs llm"]["participants"] == 1


def test_participant_csv_uses_treatment_columns(tmp_path):
    from evaluation_app.results import _participant_csv
    path = tmp_path / "p.csv"
    _participant_csv(path, analyze(stack_data())["participants"])
    header = path.read_text().splitlines()[0].split(",")
    assert {"design", "treatment_shown", "treatment_kept", "treatment_keep_rate"} <= set(header)


def test_pair_without_treatment_is_rejected():
    data = export_fixture()
    data["sessions"][0]["arms"] = ["llm", "playlist_search"]
    with pytest.raises(ValueError, match="Invalid arms"):
        analyze(data)


def test_mirrored_decisions_must_agree():
    data = export_fixture()
    data["offers"][2]["decision"] = "reject"
    with pytest.raises(ValueError, match="Mirrored decision"):
        analyze(data)


W = '{"policy":"independent","weights":{"retrieval":0.5,"stack":0.5}}'


def single_fixture():
    """Single-screen sessions: s1 sees both arms (one fallback round), s2 only the treatment."""
    t0, t1 = "2026-11-29T00:00:00+00:00", "2026-11-29T00:10:00+00:00"
    sessions = [{"id": s, "rehearsal": 0, "setup": "single", "arms": ["stack", "retrieval"], "started_at": t0,
                 "finished_at": t1, "rating": 5, "comments": None} for s in ("s1", "s2")]
    rounds = [{"id": i, "session_id": s, "status": "complete", "mode": "text_only", "seed_count": 0,
               "arm": arm, "assignment": W}
              for i, s, arm in [(1, "s1", "stack"), (2, "s1", "retrieval"), (3, "s1", "stack"),
                                (4, "s1", "retrieval"), (5, "s2", "stack")]]
    panels = [{"round_id": r["id"], "position": 0, "arm": r["arm"], "status": "ok", "elapsed_ms": 1} for r in rounds]
    panels[3]["status"] = "unavailable"                      # round 4: retrieval failed ...
    panels.append({"round_id": 4, "position": 1, "arm": "stack", "status": "ok", "elapsed_ms": 1})  # ... fallback
    offer = lambda rid, pos, rank, rec, d: {"round_id": rid, "position": pos, "rank": rank, "recording": rec,
                                            "decision": d, "play_clicks": 0}
    offers = [offer(1, 0, 1, "a", "keep"), offer(1, 0, 2, "b", None),
              offer(2, 0, 1, "c", "reject"), offer(2, 0, 2, "d", None),
              offer(3, 0, 1, "e", "keep"), offer(3, 0, 2, "f", "keep"),
              offer(4, 1, 1, "g", "keep"), offer(4, 1, 2, "h", "keep"),
              offer(5, 0, 1, "i", "keep")]
    return {"sessions": sessions, "playlist": [], "rounds": rounds, "panels": panels, "offers": offers,
            "checkpoints": []}


def test_single_compares_drawn_arms_and_ignores_fallback():
    result = analyze(single_fixture())
    assert result["screening"]["included"] == 1 and result["screening"]["no_rounds_both_arms"] == 1
    [row] = result["participants"]
    assert row["setup"] == "single" and row["design"] == "stack vs retrieval (per-turn, retrieval=0.5 stack=0.5)"
    # The failed retrieval round 4 counts against retrieval (intention to treat); its fallback is ignored.
    assert row["treatment_rounds"] == 2 and row["control_rounds"] == 2 and row["fallback_rounds"] == 1
    assert row["drawn_rounds"] == {"stack": 2, "retrieval": 2}
    assert row["treatment_stats"]["shown"] == 4 and row["treatment_stats"]["kept"] == 3   # rounds 1, 3 only
    assert row["baseline_stats"]["shown"] == 2 and row["baseline_stats"]["kept"] == 0
    assert row["treatment_stats"]["keep_rate"] == pytest.approx(3 / 10)   # kept / (TOP_K * drawn rounds)
    assert row["delta_keep_rate"] == pytest.approx(0.3)
    assert result["by_design"][row["design"]]["setup"] == "single"


def test_single_and_paired_and_weightings_never_pool():
    data, paired = single_fixture(), export_fixture()
    for r in paired["rounds"]:
        r["id"] += 100
    for table in ("panels", "offers", "checkpoints"):
        for r in paired[table]:
            r["round_id"] += 100
    for table in ("sessions", "playlist", "rounds", "panels", "offers", "checkpoints"):
        data[table] += paired[table]
    designs = set(analyze(data)["by_design"])
    assert designs == {"retrieval vs llm", "stack vs retrieval (per-turn, retrieval=0.5 stack=0.5)"}
    other = single_fixture()
    for r in other["rounds"]:
        r["assignment"] = '{"policy":"independent","weights":{"retrieval":0.3,"stack":0.7}}'
    assert set(analyze(other)["by_design"]) == {"stack vs retrieval (per-turn, retrieval=0.3 stack=0.7)"}


def test_single_panel_must_match_drawn_arm():
    data = single_fixture()
    data["panels"][0]["arm"] = "retrieval"                  # round 1 drew stack
    with pytest.raises(ValueError, match="panel arm"):
        analyze(data)


def test_single_compares_only_within_shared_modes():
    data = single_fixture()
    # Round 2 (retrieval) becomes a playlist-only round, a mode stack was never drawn in: not compared.
    data["rounds"][1]["mode"] = "playlist_only"
    [row] = analyze(data)["participants"]
    assert row["paired_modes"] == {"playlist_only": 0, "text_and_playlist": 0, "text_only": 3}
    assert row["control_rounds"] == 1 and row["delta_keep_rate"] == pytest.approx(0.3)


def test_single_rejects_mixed_weights_within_a_session():
    data = single_fixture()
    data["rounds"][0]["assignment"] = '{"policy":"independent","weights":{"retrieval":0.3,"stack":0.7}}'
    with pytest.raises(ValueError, match="mixes assignment weights"):
        analyze(data)


def test_single_three_arms_one_row_per_control_and_not_applicable_counts_against_drawn():
    data = single_fixture()
    W3 = '{"policy":"independent","weights":{"clap_plus":0.3333333333333333,"llm":0.3333333333333333,"playlist_search":0.3333333333333333}}'
    for s in data["sessions"]:
        s["arms"] = ["clap_plus", "llm", "playlist_search"]
    arm_of = {1: "clap_plus", 2: "llm", 3: "clap_plus", 4: "playlist_search", 5: "clap_plus"}
    for r in data["rounds"]:
        r["arm"], r["assignment"] = arm_of[r["id"]], W3
    for p in data["panels"]:
        p["arm"] = arm_of[p["round_id"]] if p["position"] == 0 else "clap_plus"
    data["panels"][3]["status"] = "not_applicable"            # playlist_search cannot serve round 4
    rows = {row["control"]: row for row in analyze(data)["participants"]}
    assert set(rows) == {"llm", "playlist_search"}
    assert len({row["design"] for row in rows.values()}) == 2
    assert rows["playlist_search"]["baseline_stats"]["keep_rate"] == 0        # 0 kept of 5 offered slots
    assert rows["playlist_search"]["delta_keep_rate"] == pytest.approx(0.3)
