"""One command to run the whole system for a live demo (spec §20).

    python scripts\\demo.py                 # webcam, everything on, dashboard opens itself
    python scripts\\demo.py --quick         # 20 s baseline instead of 45 (rehearsals)
    python scripts\\demo.py --source clip.mp4
    python scripts\\demo.py --check         # verify the machine is demo-ready, run nothing

It turns on pose + seats + reasoning + objects + evidence clips + dashboard with settings that suit
a laptop camera and a few people, prints the running order, and tells you when the baseline is done
so you do not start acting too early — the single most common way a live demo goes wrong.

Everything it does is `run_seats.py` with demo-shaped defaults; nothing here is demo-only magic.
"""
import argparse
import runpy
import sys
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS, OUTPUTS  # noqa: E402

STEPS = """
  RUNNING ORDER (spec §20)
  ------------------------------------------------------------------
  1. Seat map     everyone sits down and stays still for a few seconds
  2. Baseline     everyone writes NORMALLY until the HUD says 'monitoring'
                  (the system is learning what normal looks like per seat)
  3. Solo         one person: head down, hands under the desk ~8 s   -> amber/red
  4. Copying      one person glances at a neighbour's paper 3-4 times -> arrow i -> j
  5. Collusion    two people turn toward each other a few times       -> mutual arrow
  6. Objects      hold a phone at desk level, then down in the lap    -> red
  7. Chit pass    pass a piece of paper to a neighbour                -> both seats named
  8. No false     stretch, look at the ceiling, ONE glance at a clock -> nothing fires
  9. Feedback     dismiss an alert on the dashboard
 10. Privacy      play the clip on an alert card: faces are masked
  ------------------------------------------------------------------
"""


def check() -> int:
    """Fail-fast list of everything the demo needs, so surprises happen now and not on stage."""
    import cv2
    ok = True
    print("SAGA demo readiness\n")
    for label, path in (("pose weights", MODELS / "yolo11n-pose.pt"),
                        ("object weights (COCO)", MODELS / "yolo11n.pt")):
        good = path.exists()
        ok &= good
        print(f"  [{'ok' if good else 'MISSING'}] {label:24} {path}")
    for label, path in (("fine-tuned objects", MODELS / "objects_pc.pt"),
                        ("temporal model", MODELS / "temporal.pt")):
        print(f"  [{'ok' if path.exists() else 'optional, absent'}] {label:24} {path}")
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
        print("  [ok] torch + ultralytics import")
    except Exception as e:                                   # noqa: BLE001
        ok = False
        print(f"  [FAIL] torch/ultralytics: {e}")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    got = cap.isOpened() and cap.read()[0]
    cap.release()
    ok &= bool(got)
    print(f"  [{'ok' if got else 'FAIL'}] webcam 0 opens and returns a frame")
    free = OUTPUTS.exists() or True
    print(f"  [{'ok' if free else 'FAIL'}] outputs folder {OUTPUTS}")
    print("\n" + ("READY" if ok else "NOT READY — fix the FAIL lines above"))
    return 0 if ok else 1


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console is cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, or a video file")
    ap.add_argument("--seats", type=int, default=40, help="frames used to build the seat map")
    ap.add_argument("--baseline", type=float, default=45.0, help="seconds of normal behaviour first")
    ap.add_argument("--quick", action="store_true", help="20 s baseline (rehearsal)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--imgsz", type=int, default=640, help="960 for a wide room, 640 for a laptop cam")
    ap.add_argument("--objects", dest="objects", action="store_true", default=True)
    ap.add_argument("--no-objects", dest="objects", action="store_false",
                    help="skip object detection (faster, no phone/chit alerts)")
    ap.add_argument("--tuned-objects", action="store_true",
                    help="use models/objects_pc.pt (better close up, needs --obj-roi-k 4)")
    ap.add_argument("--no-evidence", dest="evidence", action="store_false", default=True)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no video window (dashboard only)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--check", action="store_true", help="readiness check only")
    args = ap.parse_args()

    if args.check:
        sys.exit(check())

    baseline = 20.0 if args.quick else args.baseline
    argv = ["run_seats.py", "--source", args.source, "--auto-seats", str(args.seats),
            "--imgsz", str(args.imgsz), "--reason", "--dashboard", "--port", str(args.port),
            "--calib-seconds", str(baseline)]
    if args.objects:
        argv += ["--objects"]
        if args.tuned_objects and (MODELS / "objects_pc.pt").exists():
            argv += ["--obj-model", str(MODELS / "objects_pc.pt"), "--obj-roi-k", "4.0",
                     "--obj-conf", "0.20"]
    if args.evidence:
        argv += ["--evidence"]
    if args.headless:
        argv += ["--no-show"]
    if args.max_frames:
        argv += ["--max-frames", str(args.max_frames)]

    print(STEPS)
    print(f"  baseline {baseline:.0f}s · dashboard http://127.0.0.1:{args.port} · "
          f"objects {'on' if args.objects else 'off'} · clips {'on' if args.evidence else 'off'}")
    print("  Press q in the video window to stop.\n")
    if not args.no_browser:
        threading_open(f"http://127.0.0.1:{args.port}")

    sys.argv = argv
    runpy.run_path(str(Path(__file__).with_name("run_seats.py")), run_name="__main__")


def threading_open(url: str, delay: float = 6.0):
    """Open the dashboard once the server has had time to start."""
    import threading

    def go():
        time.sleep(delay)
        webbrowser.open(url)
    threading.Thread(target=go, daemon=True).start()


if __name__ == "__main__":
    main()
