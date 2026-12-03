"""Summarize exported study events at the participant level.

Run ``python -m evaluation_app.results --help``. The paired keep-rate difference
is the treatment (the first of ``TREATMENTS`` in the pair: ``clap_plus``, ``stack``, then
``retrieval``) minus its assigned control, using
only rounds where both panels were available and showed at least one song. The
summary is keyed by design (``"clap_plus vs llm"``, ``"stack vs retrieval"``, ...)
and designs are never pooled. Rehearsals are a separate cohort.

Single-screen sessions (``setup == "single"``) show one recommender per round, drawn independently
each round (``rounds.arm``, weights in ``rounds.assignment``). Their difference is the participant's
treatment minus each control's kept songs per offered slot over every round the arm was drawn (empty or
failed draws count as zero keeps), compared within request mode; fallback panels (position 1) are counted
but never compared. Designs are
keyed ``"stack vs retrieval (per-turn, retrieval=0.5 stack=0.5)"``, so weightings are never pooled.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from .backends import TOP_K


TABLES = ("sessions", "playlist", "rounds", "panels", "offers", "checkpoints")
ARMS = {"retrieval", "llm", "playlist_search", "stack", "clap_plus"}
TREATMENTS = ("clap_plus", "stack", "retrieval")   # precedence: the first present is a pair's treatment
MODES = {"text_only", "text_and_playlist", "playlist_only"}
STATUSES = {"ok", "unavailable", "not_applicable"}


def _treatment(arms):
    """The treatment arm of a pair: the first of TREATMENTS present, else None."""
    return next((arm for arm in TREATMENTS if arm in arms), None)


def _unique(rows, key, label):
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"Duplicate {label}: {value}")
        result[value] = row
    return result


def _index(data):
    """Validate references before producing any metrics."""
    if not isinstance(data, dict) or any(not isinstance(data.get(table), list) for table in TABLES):
        raise ValueError("Expected a study export with sessions, rounds, panels, offers, and checkpoints lists.")
    sessions = _unique(data["sessions"], lambda r: r["id"], "session")
    playlist = _unique(data["playlist"], lambda r: (r["session_id"], r["recording"]), "playlist song")
    rounds = _unique(data["rounds"], lambda r: r["id"], "round")
    panels = _unique(data["panels"], lambda r: (r["round_id"], r["position"]), "panel")
    offers = _unique(data["offers"], lambda r: (r["round_id"], r["position"], r["rank"]), "offer")
    checkpoints = _unique(data["checkpoints"], lambda r: r["session_id"], "checkpoint")
    sizes = {"paired": lambda n: n == 2, "manual": lambda n: n == 1, "single": lambda n: n >= 2}
    for session in sessions.values():
        arms = session["arms"]
        if (not isinstance(arms, list) or session["setup"] not in sizes or not sizes[session["setup"]](len(arms))
                or len(set(arms)) != len(arms) or not set(arms) <= ARMS
                or (session["setup"] != "manual" and _treatment(arms) is None)):
            raise ValueError(f"Invalid arms for session {session['id']}")
    for session_id, _ in playlist:
        if session_id not in sessions:
            raise ValueError(f"Playlist song belongs to unknown session {session_id}")
    for row in rounds.values():
        if row["session_id"] not in sessions or row["mode"] not in MODES:
            raise ValueError(f"Invalid round {row['id']}")
    for key, panel in panels.items():
        round_row = rounds.get(panel["round_id"])
        if round_row is None or round_row["status"] != "complete":
            raise ValueError(f"Panel {key} has no complete round")
        session = sessions[round_row["session_id"]]
        arms = session["arms"]
        if session["setup"] == "single":
            # Position 0 is the drawn arm; position 1 an optional fallback by another arm.
            drawn = round_row.get("arm")
            if (drawn not in arms or panel["position"] not in (0, 1) or panel["arm"] not in arms
                    or (panel["arm"] == drawn) != (panel["position"] == 0)):
                raise ValueError(f"Invalid panel arm or position for {key}")
        elif panel["position"] not in range(len(arms)) or panel["arm"] != arms[panel["position"]]:
            raise ValueError(f"Invalid panel arm or position for {key}")
        if panel["status"] not in STATUSES:
            raise ValueError(f"Invalid panel status for {key}")
    for key, offer in offers.items():
        panel = panels.get(key[:2])
        if panel is None or panel["status"] != "ok" or not 1 <= offer["rank"] <= TOP_K:
            raise ValueError(f"Invalid offer location or rank: {key}")
        if offer["decision"] not in (None, "keep", "reject") or offer["play_clicks"] < 0:
            raise ValueError(f"Invalid offer feedback: {key}")
    for session_id, checkpoint in checkpoints.items():
        if session_id not in sessions or checkpoint["round_id"] not in rounds:
            raise ValueError(f"Invalid checkpoint for {session_id}")
        if rounds[checkpoint["round_id"]]["session_id"] != session_id:
            raise ValueError(f"Checkpoint belongs to another session: {session_id}")
    by_round = {}
    for row in data["panels"]:
        by_round.setdefault(row["round_id"], []).append(row)
    by_panel = {}
    for row in data["offers"]:
        by_panel.setdefault((row["round_id"], row["position"]), []).append(row)
    for key, rows in by_panel.items():
        recordings = [row["recording"] for row in rows]
        if len(recordings) != len(set(recordings)):
            raise ValueError(f"Repeated recording in panel {key}")
    for round_id, panel_rows in by_round.items():
        decisions = {}
        for panel in panel_rows:
            for offer in by_panel.get((round_id, panel["position"]), []):
                old = decisions.setdefault(offer["recording"], offer["decision"])
                if old != offer["decision"]:
                    raise ValueError(f"Mirrored decision differs in round {round_id}")
    return sessions, playlist, rounds, by_round, by_panel, checkpoints


def _counts():
    return {"shown": 0, "kept": 0, "rejected": 0, "undecided": 0,
            "play_clicks": 0, "empty_slots": 0, "ok_panels": 0,
            "unavailable_panels": 0, "not_applicable_panels": 0}


def _add(counts, panel, offers):
    status = panel["status"]
    counts[status + "_panels"] += 1
    counts["shown"] += len(offers)
    counts["kept"] += sum(row["decision"] == "keep" for row in offers)
    counts["rejected"] += sum(row["decision"] == "reject" for row in offers)
    counts["undecided"] += sum(row["decision"] is None for row in offers)
    counts["play_clicks"] += sum(row["play_clicks"] for row in offers)
    if status == "ok":
        counts["empty_slots"] += TOP_K - len(offers)


def _rates(counts):
    shown = counts["shown"]
    judged = counts["kept"] + counts["rejected"]
    return {**counts, "keep_rate": counts["kept"] / shown if shown else None,
            "judged_fraction": judged / shown if shown else None,
            "keep_among_judged": counts["kept"] / judged if judged else None}


def _interval(values):
    """Percentile bootstrap at participant level; suppress for a tiny pilot."""
    if len(values) < 10:
        return None
    rng = Random(718)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [draws[124], draws[4874]]


def _weights_label(assignment):
    """'retrieval=0.5 stack=0.5' from a stored assignment (JSON text or dict)."""
    value = json.loads(assignment) if isinstance(assignment, str) else assignment or {}
    return " ".join(f"{arm}={weight:g}" for arm, weight in sorted((value.get("weights") or {}).items()))


def _single_participants(session, rounds, by_round, by_panel, playlist, checkpoints):
    """One row per control, from the drawn arm's panels (position 0), compared within request mode.

    Every drawn round counts against the drawn arm, including empty, unavailable and not-applicable
    panels (intention to treat): its rate is kept songs per offered slot, kept / (TOP_K * drawn rounds).
    The participant's delta is the mean over modes in which both arms were drawn of (treatment rate -
    control rate), weighted by the pair's drawn rounds in that mode; rounds in other modes are not
    compared. Fallback panels (position 1) are counted but never compared.
    """
    arms = session["arms"]
    treatment = _treatment(arms)
    session_rounds = sorted((r for r in rounds.values() if r["session_id"] == session["id"]
                             and r["status"] == "complete"), key=lambda r: r["id"])
    mode_counts = {mode: {arm: _counts() for arm in arms} for mode in MODES}
    mode_drawn = {mode: dict.fromkeys(arms, 0) for mode in MODES}
    fallback = 0
    labels = set()
    for round_row in session_rounds:
        panels = {p["position"]: p for p in by_round.get(round_row["id"], [])}
        first = panels.get(0)
        if first is None:
            raise ValueError(f"Completed single round {round_row['id']} lacks its drawn panel")
        labels.add(_weights_label(round_row.get("assignment")))
        fallback += 1 in panels
        mode_drawn[round_row["mode"]][first["arm"]] += 1
        _add(mode_counts[round_row["mode"]][first["arm"]], first, by_panel.get((round_row["id"], 0), []))
    if len(labels) > 1:
        raise ValueError(f"Single session {session['id']} mixes assignment weights across rounds")
    label = labels.pop() if labels else ""
    itt = lambda mode, arm: mode_counts[mode][arm]["kept"] / (TOP_K * mode_drawn[mode][arm])
    total = lambda arm, modes: _rates(_sum(mode_counts[m][arm] for m in modes))
    duration = (datetime.fromisoformat(session["finished_at"])
                - datetime.fromisoformat(session["started_at"])).total_seconds()
    out = []
    for control in arms:
        if control == treatment:
            continue
        shared = sorted(m for m in MODES if mode_drawn[m][treatment] and mode_drawn[m][control])
        if not shared:
            continue
        n = {m: mode_drawn[m][treatment] + mode_drawn[m][control] for m in shared}
        delta = sum(n[m] * (itt(m, treatment) - itt(m, control)) for m in shared) / sum(n.values())
        t_rate = sum(n[m] * itt(m, treatment) for m in shared) / sum(n.values())
        c_rate = sum(n[m] * itt(m, control) for m in shared) / sum(n.values())
        t, c = total(treatment, shared), total(control, shared)
        out.append({
            "session_id": session["id"], "setup": "single", "treatment": treatment, "control": control,
            "baseline": control, "design": f"{treatment} vs {control} (per-turn, {label})",
            "panel_a": None, "panel_b": None, "rounds": len(session_rounds),
            "paired_rounds": sum(n.values()),
            "treatment_rounds": sum(mode_drawn[m][treatment] for m in shared),
            "control_rounds": sum(mode_drawn[m][control] for m in shared),
            "drawn_rounds": {arm: sum(mode_drawn[m][arm] for m in MODES) for arm in arms},
            "fallback_rounds": fallback,
            "paired_modes": {mode: n.get(mode, 0) for mode in sorted(MODES)},
            "mode_results": {
                mode: {"paired_rounds": n.get(mode, 0),
                       "treatment": {**_rates(mode_counts[mode][treatment]), "drawn": mode_drawn[mode][treatment]},
                       "baseline": {**_rates(mode_counts[mode][control]), "drawn": mode_drawn[mode][control]}}
                for mode in sorted(MODES)
            },
            "treatment_stats": {**t, "keep_rate": t_rate, "shown_keep_rate": t["keep_rate"]},
            "baseline_stats": {**c, "keep_rate": c_rate, "shown_keep_rate": c["keep_rate"]},
            "delta_keep_rate": delta,
            "overlap_recordings": None,
            "all_rounds": {arm: total(arm, MODES) for arm in arms},
            "duration_seconds": duration,
            "final_playlist_size": sum(key[0] == session["id"] for key in playlist),
            "final_rating": session["rating"],
            "round_five_rating": checkpoints.get(session["id"], {}).get("rating"),
        })
    return out


def _sum(counts):
    out = _counts()
    for c in counts:
        for key, value in c.items():
            out[key] += value
    return out


def analyze(data, *, cohort="live"):
    """Return privacy-conscious participant rows and per-design summaries."""
    if cohort not in ("live", "rehearsal"):
        raise ValueError("Cohort must be live or rehearsal.")
    sessions, playlist, rounds, by_round, by_panel, checkpoints = _index(data)
    screening = {"sessions": len(sessions), "included": 0, "other_cohort": 0,
                 "manual": 0, "incomplete": 0, "no_paired_rounds": 0, "no_rounds_both_arms": 0}
    participants = []
    for session in sessions.values():
        if bool(session["rehearsal"]) != (cohort == "rehearsal"):
            screening["other_cohort"] += 1
            continue
        if session["setup"] == "manual":
            screening["manual"] += 1
            continue
        if not session["finished_at"]:
            screening["incomplete"] += 1
            continue
        if session["setup"] == "single":
            rows = _single_participants(session, rounds, by_round, by_panel, playlist, checkpoints)
            screening["included" if rows else "no_rounds_both_arms"] += 1
            participants.extend(rows)
            continue
        arms = session["arms"]
        treatment = _treatment(arms)
        baseline = next(arm for arm in arms if arm != treatment)
        all_counts = {arm: _counts() for arm in arms}
        paired_counts = {arm: _counts() for arm in arms}
        modes = dict.fromkeys(sorted(MODES), 0)
        mode_counts = {mode: {arm: _counts() for arm in arms} for mode in MODES}
        overlap = paired_rounds = 0
        session_rounds = [r for r in rounds.values() if r["session_id"] == session["id"]
                          and r["status"] == "complete"]
        for round_row in session_rounds:
            round_id = round_row["id"]
            panels = sorted(by_round.get(round_id, []), key=lambda p: p["position"])
            if len(panels) != 2:
                raise ValueError(f"Completed paired round {round_id} lacks two panels")
            for panel in panels:
                _add(all_counts[panel["arm"]], panel, by_panel.get((round_id, panel["position"]), []))
            if all(panel["status"] == "ok" and by_panel.get((round_id, panel["position"]))
                   for panel in panels):
                paired_rounds += 1
                modes[round_row["mode"]] += 1
                recordings = []
                for panel in panels:
                    offers = by_panel[(round_id, panel["position"])]
                    _add(paired_counts[panel["arm"]], panel, offers)
                    _add(mode_counts[round_row["mode"]][panel["arm"]], panel, offers)
                    recordings.append({offer["recording"] for offer in offers})
                overlap += len(recordings[0] & recordings[1])
        if not paired_rounds:
            screening["no_paired_rounds"] += 1
            continue
        screening["included"] += 1
        paired = {arm: _rates(counts) for arm, counts in paired_counts.items()}
        duration = (datetime.fromisoformat(session["finished_at"])
                    - datetime.fromisoformat(session["started_at"])).total_seconds()
        participants.append({
            "session_id": session["id"], "setup": "paired", "treatment": treatment, "control": baseline,
            "baseline": baseline, "design": f"{treatment} vs {baseline}",
            "panel_a": arms[0], "panel_b": arms[1], "rounds": len(session_rounds),
            "paired_rounds": paired_rounds, "paired_modes": modes,
            "mode_results": {
                mode: {"paired_rounds": modes[mode],
                       "treatment": _rates(counts[treatment]),
                       "baseline": _rates(counts[baseline])}
                for mode, counts in sorted(mode_counts.items())
            },
            "treatment_stats": paired[treatment], "baseline_stats": paired[baseline],
            "delta_keep_rate": paired[treatment]["keep_rate"] - paired[baseline]["keep_rate"],
            "overlap_recordings": overlap,
            "all_rounds": {arm: _rates(counts) for arm, counts in all_counts.items()},
            "duration_seconds": duration,
            "final_playlist_size": sum(key[0] == session["id"] for key in playlist),
            "final_rating": session["rating"],
            "round_five_rating": checkpoints.get(session["id"], {}).get("rating"),
        })
    by_design = {}
    for design in sorted({row["design"] for row in participants}):
        rows = [row for row in participants if row["design"] == design]
        deltas = [row["delta_keep_rate"] for row in rows]
        by_design[design] = {
            "treatment": rows[0]["treatment"], "control": rows[0]["control"],
            "setup": rows[0]["setup"], "participants": len(rows), "mean_participant_delta": mean(deltas),
            "median_participant_delta": median(deltas),
            "participant_delta_ci95": _interval(deltas),
            "mean_treatment_keep_rate": mean(row["treatment_stats"]["keep_rate"] for row in rows),
            "mean_baseline_keep_rate": mean(row["baseline_stats"]["keep_rate"] for row in rows),
            "paired_rounds": sum(row["paired_rounds"] for row in rows),
            "treatment_shown": sum(row["treatment_stats"]["shown"] for row in rows),
            "treatment_kept": sum(row["treatment_stats"]["kept"] for row in rows),
            "baseline_shown": sum(row["baseline_stats"]["shown"] for row in rows),
            "baseline_kept": sum(row["baseline_stats"]["kept"] for row in rows),
        }
    return {"schema_version": 3, "cohort": cohort, "primary_metric":
            "mean of participant (treatment keep/shown minus assigned control keep/shown) "
            "over rounds with at least one offer in both panels (paired); single, per-turn: kept per offered "
            "slot over every round the arm was drawn (empty draws count as zero), within request mode",
            "screening": screening, "by_design": by_design, "participants": participants}


def _participant_csv(path, rows):
    fields = ("session_id", "setup", "design", "treatment", "baseline", "panel_a", "panel_b", "rounds", "paired_rounds",
              "treatment_shown", "treatment_kept", "treatment_keep_rate", "baseline_shown",
              "baseline_kept", "baseline_keep_rate", "delta_keep_rate", "overlap_recordings",
              "duration_seconds", "final_playlist_size", "final_rating", "round_five_rating")
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row.get(key) for key in fields},
                             "treatment_shown": row["treatment_stats"]["shown"],
                             "treatment_kept": row["treatment_stats"]["kept"],
                             "treatment_keep_rate": row["treatment_stats"]["keep_rate"],
                             "baseline_shown": row["baseline_stats"]["shown"],
                             "baseline_kept": row["baseline_stats"]["kept"],
                             "baseline_keep_rate": row["baseline_stats"]["keep_rate"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSON from evaluation_app --export")
    parser.add_argument("--output", type=Path, required=True, help="New metrics JSON; never overwrites")
    parser.add_argument("--participants-csv", type=Path, help="Optional participant-level CSV")
    parser.add_argument("--cohort", choices=("live", "rehearsal"), default="live")
    args = parser.parse_args()
    if args.participants_csv and args.output.resolve() == args.participants_csv.resolve():
        parser.error("Metrics JSON and participant CSV need different paths.")
    for path in (args.output, args.participants_csv):
        if path and path.exists():
            parser.error(f"Output already exists: {path}")
    try:
        result = analyze(json.loads(args.input.read_text(encoding="utf-8")), cohort=args.cohort)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Invalid study export: {exc}")
    if not result["screening"]["sessions"]:
        parser.error("The export has no sessions. Check that --export used the same --db as the app.")
    for path in (args.output, args.participants_csv):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write("\n")
    if args.participants_csv:
        _participant_csv(args.participants_csv, result["participants"])
    print(f"Included {result['screening']['included']} completed {args.cohort} paired/single sessions.")
    for design, summary in result["by_design"].items():
        print(f"{design}: n={summary['participants']}, mean paired keep-rate difference="
              f"{summary['mean_participant_delta']}")


if __name__ == "__main__":
    main()
