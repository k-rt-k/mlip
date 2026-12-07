"""Single-screen setup: per-turn independent assignment, storage, app flow and fallback."""
import json
from random import Random
import sqlite3

import pytest

from evaluation_app.app import create_app
from evaluation_app.assignment import Assignment
from evaluation_app.backends import RehearsalBackends
from evaluation_app.study import Study


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("MLIP_STUDY_TREATMENT", "MLIP_STUDY_CONTROLS", "MLIP_STUDY_SETUP", "MLIP_STUDY_ARM_WEIGHTS"):
        monkeypatch.delenv(name, raising=False)


# --- assignment -------------------------------------------------------------------------------

def test_parse_normalises_and_orders_treatment_first():
    a = Assignment.parse("retrieval=1, stack=3")
    assert a.weights == {"retrieval": 0.25, "stack": 0.75}
    assert a.arms == ("stack", "retrieval") and a.treatment == "stack"
    assert a.describe() == {"policy": "independent", "weights": {"retrieval": 0.25, "stack": 0.75}}
    assert Assignment.parse("stack=1,retrieval=1,llm=2").arms == ("stack", "llm", "retrieval")
    assert Assignment.parse("llm=1,clap_plus=1,playlist_search=1").arms == ("clap_plus", "llm", "playlist_search")
    assert Assignment.parse("stack=1,clap_plus=1").treatment == "clap_plus"


@pytest.mark.parametrize("text", ["stack=1", "stack=1,bogus=1", "stack=0,retrieval=1", "stack=-1,retrieval=1",
                                  "llm=1,playlist_search=1", "retrieval=1,stack=1,", "stack", "stack=1,stack=2",
                                  "retrieval=1,llm=1,stack=x", "stack=inf,retrieval=1", "stack=nan,retrieval=1"])
def test_parse_rejects_bad_weights(text):
    if text == "retrieval=1,stack=1,":          # trailing comma is fine
        assert Assignment.parse(text).arms == ("stack", "retrieval")
        return
    with pytest.raises(ValueError):
        Assignment.parse(text)


def test_draw_frequencies_match_weights():
    a = Assignment.parse("stack=0.7,retrieval=0.3")
    rng = Random(0)
    draws = [a.draw(rng) for _ in range(10_000)]
    assert abs(draws.count("stack") / len(draws) - 0.7) < 0.02


def test_draw_ignores_history():
    a = Assignment.equal("stack", ("retrieval",))
    state = Random(5).getstate()
    r1, r2 = Random(), Random()
    r1.setstate(state)
    r2.setstate(state)
    first = a.draw(r1)
    for _ in range(3):                    # earlier rounds in another session do not change the next draw
        Assignment.equal("stack", ("retrieval",)).draw(Random(9))
    assert a.draw(r2) == first


# --- study storage ----------------------------------------------------------------------------

def test_single_session_draws_and_stores_each_round(tmp_path):
    study = Study(tmp_path / "s.sqlite", treatment="stack", controls=("retrieval",), rng=Random(1))
    session = study.create(False, "single")
    assert json.loads(study.session(session)["arms"]) == ["stack", "retrieval"]
    arms = []
    for _ in range(8):
        round_id, _, _, arm = study.start_round(session, True)
        arms.append(arm)
        study.finalize_round(round_id, None, [{"arm": arm, "tracks": [], "status": "ok", "elapsed_ms": 1}])
    expected = [Assignment.equal("stack", ("retrieval",)).draw(r) for r in [Random(1)] for _ in range(8)]
    assert arms == expected and set(arms) == {"stack", "retrieval"}
    with study.connect() as db:
        rows = db.execute("SELECT arm, assignment FROM rounds ORDER BY id").fetchall()
    assert [r["arm"] for r in rows] == arms
    assert json.loads(rows[0]["assignment"])["weights"] == {"retrieval": 0.5, "stack": 0.5}


def test_paired_rounds_leave_arm_empty(tmp_path):
    study = Study(tmp_path / "p.sqlite", treatment="stack", controls=("retrieval",))
    session = study.create(False, "paired")
    *_, arm = study.start_round(session, True)
    assert arm is None
    with study.connect() as db:
        assert tuple(db.execute("SELECT arm, assignment FROM rounds").fetchone()) == (None, None)


def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE rounds (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,
                      started_at TEXT NOT NULL, mode TEXT NOT NULL, seed_count INTEGER NOT NULL,
                      eligible_seed_count INTEGER, status TEXT NOT NULL)""")
    Study(path, treatment="stack", controls=("retrieval",))
    with sqlite3.connect(path) as db:
        cols = {row[1] for row in db.execute("PRAGMA table_info(rounds)")}
    assert {"arm", "assignment"} <= cols


def test_assignment_must_match_design(tmp_path):
    with pytest.raises(ValueError):
        Study(tmp_path / "x.sqlite", treatment="stack", controls=("retrieval",),
              assignment=Assignment.parse("stack=1,llm=1"))


# --- app --------------------------------------------------------------------------------------

def _client(tmp_path, **kw):
    return create_app(tmp_path / "single.sqlite", setup="single", rehearsal=True, **kw).test_client()


def test_single_app_shows_one_panel_per_round(tmp_path):
    client = _client(tmp_path, arm_weights="stack=1,retrieval=1", rng=Random(3))
    assert client.post("/api/session", json={"consent": True}).status_code == 200
    expected = [Assignment.parse("stack=1,retrieval=1").draw(r) for r in [Random(3)] for _ in range(4)]
    for i in range(4):
        state = client.post("/api/recommend", json={"prompt": f"synthetic request {i}"}).get_json()
        panels = state["round"]["panels"]
        assert len(panels) == 1 and panels[0]["position"] == 0 and "arm" not in panels[0]
        assert len(panels[0]["offers"]) == 5
    track = panels[0]["offers"][0]["video_id"]
    kept = client.post("/api/action", json={"action": "keep", "round_id": state["round"]["id"],
                                            "position": 0, "video_id": track}).get_json()
    assert [t["video_id"] for t in kept["playlist"]] == [track]
    db = sqlite3.connect(tmp_path / "single.sqlite")
    assert [r[0] for r in db.execute("SELECT arm FROM rounds ORDER BY id")] == expected
    assert [r[0] for r in db.execute("SELECT arm FROM panels ORDER BY round_id")] == expected


class FailingStack(RehearsalBackends):
    def recommend(self, arm, prompt, seeds, exclusions, ignored=frozenset()):
        if arm == "stack":
            raise RuntimeError("down")
        return super().recommend(arm, prompt, seeds, exclusions, ignored)


def test_failed_drawn_arm_falls_back_and_is_recorded(tmp_path):
    client = create_app(tmp_path / "f.sqlite", setup="single", rehearsal=True, backends=FailingStack(),
                        arm_weights="stack=1,retrieval=1", rng=Random(0)).test_client()
    client.post("/api/session", json={"consent": True})
    seen = set()
    for i in range(6):
        state = client.post("/api/recommend", json={"prompt": f"synthetic {i}"}).get_json()
        shown = [p for p in state["round"]["panels"] if p["offers"]]
        assert len(shown) == 1 and len(state["round"]["panels"]) == 1   # the empty drawn panel is not sent
        seen.add(shown[0]["position"])
    assert seen == {0, 1}          # retrieval draws shown at 0; stack draws fall back to retrieval at 1
    db = sqlite3.connect(tmp_path / "f.sqlite")
    rows = db.execute("""SELECT r.arm, p.position, p.arm, p.status FROM rounds r JOIN panels p
                         ON p.round_id = r.id ORDER BY r.id, p.position""").fetchall()
    for r_arm, pos, p_arm, status in rows:
        if pos == 0:
            assert p_arm == r_arm
        else:
            assert (p_arm, status) == ("retrieval", "ok")
    assert all(status == "unavailable" for r_arm, pos, _, status in rows if pos == 0 and r_arm == "stack")


def test_public_study_setup_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLIP_STUDY_DB", str(tmp_path / "pub.sqlite"))
    monkeypatch.setenv("MLIP_STUDY_SETUP", "single")
    monkeypatch.setenv("MLIP_STUDY_ARM_WEIGHTS", "stack=2,retrieval=1")
    app = create_app(public_study=True, backends=RehearsalBackends())
    assert b'data-setup="single"' in app.test_client().get("/").data
    monkeypatch.setenv("MLIP_STUDY_SETUP", "triple")
    with pytest.raises(ValueError, match="MLIP_STUDY_SETUP"):
        create_app(public_study=True, backends=RehearsalBackends())
    monkeypatch.setenv("MLIP_STUDY_SETUP", "single")
    monkeypatch.setenv("MLIP_STUDY_ARM_WEIGHTS", "stack=1")
    with pytest.raises(ValueError, match="MLIP_STUDY_ARM_WEIGHTS"):
        create_app(public_study=True, backends=RehearsalBackends())


def test_session_keeps_the_weights_it_started_with(tmp_path):
    path = tmp_path / "w.sqlite"
    old = Study(path, treatment="stack", controls=("retrieval",), assignment=Assignment.parse("stack=1,retrieval=1"))
    session = old.create(False, "single")
    new = Study(path, treatment="stack", controls=("retrieval",), assignment=Assignment.parse("stack=9,retrieval=1"))
    new.start_round(session, True)
    fresh = new.create(False, "single")
    with new.connect() as db:
        stored = [json.loads(r[0])["weights"] for r in db.execute("SELECT assignment FROM sessions ORDER BY rowid")]
        drawn_with = json.loads(db.execute("SELECT assignment FROM rounds").fetchone()[0])["weights"]
    assert stored == [{"retrieval": 0.5, "stack": 0.5}, {"retrieval": 0.1, "stack": 0.9}] and fresh
    assert drawn_with == {"retrieval": 0.5, "stack": 0.5}


def test_weights_take_precedence_over_unit_treatment_and_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("MLIP_STUDY_DB", str(tmp_path / "pub.sqlite"))
    monkeypatch.setenv("MLIP_STUDY_SETUP", "single")
    monkeypatch.setenv("MLIP_STUDY_TREATMENT", "clap_plus")          # as in the unit files
    monkeypatch.setenv("MLIP_STUDY_CONTROLS", "llm,playlist_search")
    monkeypatch.setenv("MLIP_STUDY_ARM_WEIGHTS", "clap_plus=2,llm=1,playlist_search=1,retrieval=1")
    client = create_app(public_study=True, backends=RehearsalBackends()).test_client()
    client.post("/api/session", json={"consent": True})
    db = sqlite3.connect(tmp_path / "pub.sqlite")
    assert json.loads(db.execute("SELECT arms FROM sessions").fetchone()[0]) == [
        "clap_plus", "llm", "playlist_search", "retrieval"]


def test_single_empty_message_is_neutral():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "static" / "app.js").read_text()
    assert "single ? messages.ok : messages[panel.status]" in js


# --- earlier offers: rejected songs never return, ignored songs come last ---------------------

def test_ignored_offers_listed_after_fresh_and_rejected_never_return(tmp_path):
    class SameOrder(RehearsalBackends):        # every arm ranks the fixtures in one order
        def recommend(self, arm, prompt, seeds, exclusions, ignored=frozenset()):
            return super().recommend("retrieval", prompt, seeds, exclusions, ignored)

    client = create_app(tmp_path / "a.sqlite", setup="single", backends=SameOrder()).test_client()
    assert client.post("/api/session", json={"consent": True}).status_code == 200
    rounds = []

    def suggest():
        r = client.post("/api/recommend", json={"prompt": "jazz"}).get_json()["round"]
        rounds.append(r)
        return [t["video_id"] for t in r["panels"][0]["offers"]]

    first = suggest()
    assert len(first) == 5
    assert client.post("/api/action", json={"round_id": rounds[0]["id"], "position": 0, "video_id": first[0],
                                            "action": "reject"}).status_code == 200
    second = suggest()                          # 10 fixtures: 4 ignored, 1 rejected, 5 never shown
    assert len(second) == 5 and not set(first) & set(second)
    third = suggest()                           # nothing fresh is left: ignored ones return, rejected never
    assert first[0] not in third and len(third) == 5
    assert third == [v for v in [*first[1:], *second] if v in third][:5]   # the arm's own order among them


def test_study_ignored_is_undecided_offers_of_the_session(tmp_path):
    study = Study(tmp_path / "s.sqlite", treatment="stack", controls=("retrieval",), rng=Random(1))
    session, other = study.create(False, "single"), study.create(False, "single")
    for sid in (session, other):
        round_id, _, _, arm = study.start_round(sid, True)
        tracks = [{"video_id": f"vid{sid[:4]}{i:04d}"[:11], "title": "t", "artists": ["a"],
                   "recording_key": f"isrc:{sid[:4]}{i}"} for i in range(3)]
        study.finalize_round(round_id, None, [{"arm": arm, "tracks": tracks, "status": "ok", "elapsed_ms": 1}])
    assert study.ignored(session) == {(f"vid{session[:4]}{i:04d}"[:11], f"isrc:{session[:4]}{i}") for i in range(3)}
    vid = f"vid{session[:4]}0000"[:11]
    study.action(session, 1, 0, vid, "reject")
    assert (vid, f"isrc:{session[:4]}0") not in study.ignored(session)
