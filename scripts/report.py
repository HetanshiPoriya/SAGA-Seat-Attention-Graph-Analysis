"""P9: post-exam report from a recorded session (spec §19 P9 "post-exam report").

    python scripts\\report.py                      # the most recent session in outputs\\saga.db
    python scripts\\report.py --session 3f9a...    # a specific one
    python scripts\\report.py --list

Reads only what the database holds — seat labels, rule ids, times, reasons, feedback and clip
references. No images, no identities: the report is about seats, and it says "observed behaviour",
never "cheating". Invigilator feedback is included where it exists, including alerts the invigilator
dismissed, because a report that hides its own false alarms is not an honest record.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUTPUTS  # noqa: E402
from reasoner.store import Store  # noqa: E402

RULE_TEXT = {
    "SIDE_GLANCE_REPEAT": "repeated sideward glances",
    "LONG_SIDE_LOOK": "long look to the side",
    "HANDS_BELOW_DESK": "looking down with hands below the desk",
    "TURNED_AROUND": "turned around toward the back",
    "HAND_NEAR_FACE": "hand held near the face or ear",
    "OBJECT_IN_USE": "prohibited object in the hand",
    "PHONE_IN_LAP": "prohibited object below desk level",
    "COPYING_ONE_WAY": "one-way attention toward a neighbour's desk",
    "MUTUAL_ORIENTATION": "mutual orientation with a neighbour",
    "CHIT_TRANSFER": "object passed between seats",
    "ATTENTION_HUB": "several seats oriented toward one seat (informational)",
    "UNUSUAL_PATTERN": "unusual movement pattern (model note, no rule matched)",
}


def fmt_t(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(OUTPUTS / "saga.db"))
    ap.add_argument("--session", help="session id (default: the most recent)")
    ap.add_argument("--list", action="store_true", help="list sessions and exit")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not Path(args.db).exists():
        sys.exit(f"no database at {args.db} — run the pipeline with --reason first")
    store = Store(args.db)
    db = store.db

    sessions = db.execute("SELECT id, name, source, started_at FROM exam_session "
                          "ORDER BY started_at DESC").fetchall()
    if not sessions:
        sys.exit("no sessions recorded yet")
    if args.list:
        for sid, name, source, started in sessions:
            n = db.execute("SELECT COUNT(*) FROM alert WHERE session_id = ?", (sid,)).fetchone()[0]
            print(f"  {sid[:8]}  {time.strftime('%Y-%m-%d %H:%M', time.localtime(started))}  "
                  f"{name:<34} {n:>3} alerts")
        return

    sid, name, source, started = next((s for s in sessions if args.session and
                                       s[0].startswith(args.session)), sessions[0])
    events = db.execute("SELECT seat, rule_id, fired_t, message, weight, related FROM behaviour_event "
                        "WHERE session_id = ? ORDER BY fired_t", (sid,)).fetchall()
    alerts = db.execute("SELECT id, seat, level, risk, t, reasons, related FROM alert "
                        "WHERE session_id = ? ORDER BY t", (sid,)).fetchall()
    verdicts = store.feedback_for([a[0] for a in alerts])
    clips = {r[0]: r[1] for r in db.execute(
        "SELECT alert_id, id FROM evidence_clip WHERE session_id = ? AND deleted_at IS NULL", (sid,))}

    span = max([e[2] for e in events] + [a[4] for a in alerts] + [0.0])
    seats = sorted({e[0] for e in events} | {a[1] for a in alerts})
    by_seat_alerts = defaultdict(list)
    for a in alerts:
        by_seat_alerts[a[1]].append(a)
    by_seat_events = defaultdict(list)
    for e in events:
        by_seat_events[e[0]].append(e)

    md = [f"# Post-exam report — {name}\n",
          f"Session `{sid[:8]}` · source `{source}` · "
          f"recorded {time.strftime('%Y-%m-%d %H:%M', time.localtime(started))} · "
          f"monitored {fmt_t(span)} (mm:ss)\n",
          "This report describes **observed behaviour** only. It is decision support for a human "
          "invigilator, never a finding of misconduct. Identity is the seat label; no faces, names "
          "or images are stored.\n",
          "## Summary\n",
          f"- seats with any logged observation: **{len(seats)}**",
          f"- behaviour events: **{len(events)}**",
          f"- alerts raised: **{len(alerts)}** ({sum(1 for a in alerts if a[2] == 'red')} red, "
          f"{sum(1 for a in alerts if a[2] == 'amber')} amber)",
          f"- invigilator feedback: {Counter(verdicts.values()) or 'none recorded'}",
          f"- evidence clips retained: {len(clips)}\n"]

    kinds = Counter(e[1] for e in events)
    if kinds:
        md += ["## What was observed\n", "| observation | times |", "|---|---|"]
        md += [f"| {RULE_TEXT.get(k, k)} | {n} |" for k, n in kinds.most_common()]
        md.append("")

    if alerts:
        md += ["## Alerts, in order\n",
               "| time | seat | level | risk | related | invigilator | clip | reasons |",
               "|---|---|---|---|---|---|---|---|"]
        for aid, seat, level, risk, t, reasons, related in alerts:
            rs = "; ".join(json.loads(reasons or "[]"))
            rel = ", ".join(json.loads(related or "[]")) or "–"
            md.append(f"| {fmt_t(t)} | {seat} | {level} | {risk:.2f} | {rel} | "
                      f"{verdicts.get(aid, '—')} | {'yes' if aid in clips else '–'} | {rs} |")
        md.append("")

    md += ["## Per seat\n", "| seat | events | alerts | highest level | first | last |", "|---|---|---|---|---|---|"]
    order = {"green": 0, "amber": 1, "red": 2}
    for s in seats:
        evs, als = by_seat_events[s], by_seat_alerts[s]
        top = max((a[2] for a in als), key=lambda level: order.get(level, 0), default="–")
        times = [e[2] for e in evs] + [a[4] for a in als]
        md.append(f"| {s} | {len(evs)} | {len(als)} | {top} | {fmt_t(min(times))} | {fmt_t(max(times))} |")
    md.append("")

    pairs = Counter()
    for seat, rule, t, message, weight, related in events:
        for other in json.loads(related or "[]"):
            pairs[tuple(sorted((seat, other)))] += 1
    if pairs:
        md += ["## Seat pairs that came up together\n", "| pair | observations |", "|---|---|"]
        md += [f"| {a} ↔ {b} | {n} |" for (a, b), n in pairs.most_common(10)]
        md.append("\nA pair appearing here means attention or an object moved between those seats. "
                  "It is a pointer for review, not a conclusion.\n")

    dismissed = [a for a in alerts if verdicts.get(a[0]) == "dismiss"]
    if dismissed:
        md += [f"## Alerts the invigilator dismissed ({len(dismissed)})\n",
               "Kept deliberately: these are the system's false alarms, and tuning should use them.\n"]
        for aid, seat, level, risk, t, reasons, related in dismissed:
            md.append(f"- {fmt_t(t)} seat {seat} ({level}): " + "; ".join(json.loads(reasons or "[]")))
        md.append("")

    out = Path(args.out) if args.out else OUTPUTS / f"report_{sid[:8]}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    store.close()
    print("\n".join(md))
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
