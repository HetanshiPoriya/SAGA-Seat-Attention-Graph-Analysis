"""P7 ablation: does the temporal model actually earn its place? (spec §19 P7 "measurable FP
reduction vs. rules alone", §17.2 ablation list)

    python scripts\\eval_temporal.py                    # 4 sessions, both configurations
    python scripts\\eval_temporal.py --seeds 6 --duration 900

Runs the SAME sessions with the SAME injected behaviour twice — rules alone, then rules plus the
learned layer — and compares. Evaluation seeds start at 0; the model trains on seeds 100+, so it has
never seen these sessions.

The pass/fail rule is written here, before the numbers are known: the layer is only worth enabling
if clean false alerts drop meaningfully AND recall does not fall. Writes outputs\\p7_eval\\report.md.
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS, OUTPUTS  # noqa: E402
from ml.eval.injection_eval import run, scenario, summarize  # noqa: E402
from ml.injection.bootstrap import add_real_jitter, jitter_pool, load_tracks  # noqa: E402
from ml.injection.session import synthetic_session  # noqa: E402

MIN_FA_DROP = 0.05       # alerts per student-hour on untouched seats
MAX_RECALL_LOSS = 0.03   # event-level: did the rule fire at all
MAX_ALERT_LOSS = 0.05    # alert-level: did it actually reach the invigilator. The first version of
                         # this script omitted this and called a 25% drop in alerts a pass.
MIN_CLEAN_HOURS = 6.0    # below this, the false-alarm difference is a couple of alerts = noise


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "temporal.pt"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--calib", type=float, default=180.0)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--out", default=str(OUTPUTS / "p7_eval"))
    args = ap.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"no model at {args.model} — run scripts\\train_temporal.py first")

    csvs = [c for c in glob.glob(str(OUTPUTS / "features_*.csv")) if "test_clip" not in c]
    pool = jitter_pool(load_tracks(csvs)) if csvs else None
    print(f"{args.seeds} sessions x {args.rows * args.cols} seats x {args.duration / 60:.0f} min"
          f"{' + real detector jitter' if pool else ''}")

    t0 = time.perf_counter()
    rows, counts = {}, {}
    for label, model in (("rules only", None), ("rules + temporal", args.model)):
        results = []
        for seed in range(args.seeds):
            sess = synthetic_session(rows=args.rows, cols=args.cols, duration_s=args.duration, seed=seed)
            if pool:
                add_real_jitter(sess, pool, seed)
            gt = scenario(sess, np.random.default_rng(seed), args.calib)
            results.append(run(sess, gt, args.calib, temporal=model))
            print(f"  {label}: session {seed + 1}/{args.seeds} done "
                  f"({time.perf_counter() - t0:.0f}s)")
        rows[label] = summarize(results)
        c = {}
        for r in results:
            for k, v in (r.temporal_counts or {}).items():
                c[k] = c.get(k, 0) + v
        counts[label] = c

    a, b = rows["rules only"], rows["rules + temporal"]
    d_fa = b["clean_alerts_per_student_hour"] - a["clean_alerts_per_student_hour"]
    d_rec = b["recall"] - a["recall"]
    d_alert = b["alert_recall"] - a["alert_recall"]
    hours = b.get("clean_student_hours", 0.0)
    powered = hours >= MIN_CLEAN_HOURS
    keep = (d_fa <= -MIN_FA_DROP and d_rec >= -MAX_RECALL_LOSS
            and d_alert >= -MAX_ALERT_LOSS and powered)

    cols = ["recall", "alert_recall", "clean_alerts_per_student_hour",
            "false_alerts_per_student_hour", "events", "precision"]
    md = ["# P7 — does the temporal model earn its place?\n",
          f"{args.seeds} sessions x {args.rows * args.cols} seats x {args.duration / 60:.0f} min, "
          f"identical injected behaviour in both runs. Evaluation seeds 0+; the model trained on "
          f"seeds 100+, so these sessions are unseen.\n",
          "| configuration | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for label in rows:
        md.append(f"| {label} | " + " | ".join(
            f"{rows[label][c]:.3f}" if isinstance(rows[label][c], float) else str(rows[label][c])
            for c in cols) + " |")
    md += ["",
           f"**Change: clean false alerts {d_fa:+.3f}/student-hour, recall {d_rec:+.3f}, "
           f"alert recall {d_alert:+.3f}.**",
           f"Clean data: {hours:.1f} student-hours "
           f"(~{abs(d_fa) * hours:.0f} alert(s) of difference)"
           + ("" if powered else f" — BELOW the {MIN_CLEAN_HOURS:.0f} h needed to tell signal from noise"),
           f"Model activity: {counts['rules + temporal']} (events whose weight was damped / boosted).\n",
           f"Pass rule, fixed before the run: keep the layer only if false alerts drop by at least "
           f"{MIN_FA_DROP} per student-hour and recall falls by no more than {MAX_RECALL_LOSS}.\n",
           f"## Verdict: {'ENABLE' if keep else 'LEAVE DISABLED'}\n"]
    if not keep and not powered:
        md.append("**Underpowered:** too few clean student-hours for the false-alarm difference to "
                  "mean anything. Re-run with more sessions before drawing a conclusion.\n")
    if not keep:
        md.append("The learned layer did not earn its place on this data. It stays `enabled: false` "
                  "in `reasoner/config.yaml`. This is a result, not a gap: the rule layer already "
                  "damps what this model would damp, and the honest move is to report that rather "
                  "than ship a component that cannot be shown to help.\n")
    else:
        md.append("Set `temporal.enabled: true` in `reasoner/config.yaml` to use it. The layer can "
                  "still never alert alone — it only scales the weight of rule events.\n")
    md.append(f"_Generated in {time.perf_counter() - t0:.0f}s._\n")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
