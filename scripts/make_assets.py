"""Generate the images the README shows (docs\\dashboard.png, docs\\perception.gif).

    python scripts\\make_assets.py              # both
    python scripts\\make_assets.py --only gif

Reproducible on purpose: screenshots in a README rot, and a reader who cannot regenerate them has
to take them on trust. Everything here runs the real pipeline — the dashboard shot is a live page
served by api/app.py with the scripted demo class behind it, not a mock-up.

Needs: Microsoft Edge (headless screenshot) and a `seats_*.mp4` from `run_seats.py --save`.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUTPUTS, PROJECT_ROOT  # noqa: E402

DOCS = PROJECT_ROOT / "docs"
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


def edge() -> str | None:
    return next((p for p in EDGE if Path(p).exists()), None)


def dashboard_png(port: int, speed: float, wait_until: float, out: Path, seat: str = "",
                  feedback: int = 0) -> bool:
    """Run the scripted demo class, wait until it has alerts, screenshot the live page."""
    exe = edge()
    if not exe:
        print("  Edge not found — skipping the dashboard screenshot")
        return False
    import json
    import urllib.request

    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "dashboard.py"), "--demo", "--no-browser",
         "--speed", str(speed), "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(PROJECT_ROOT))
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 180
        state = {}
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{url}/api/state", timeout=2) as r:
                    state = json.load(r)
                if state.get("health", {}).get("t", 0) >= wait_until and state.get("alerts"):
                    break
            except Exception:                                  # noqa: BLE001 — server still starting
                pass
            time.sleep(1.0)
        print(f"  demo at t={state.get('health', {}).get('t', 0):.0f}s, "
              f"{len(state.get('alerts', []))} alerts, {len(state.get('edges', []))} SAG edges")
        # exercise the feedback loop so the screenshot shows rule tuning, not an empty panel
        for alert in state.get("alerts", [])[:feedback]:
            req = urllib.request.Request(
                f"{url}/api/alerts/{alert['id']}/feedback",
                data=json.dumps({"verdict": "dismiss"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                urllib.request.urlopen(req, timeout=3).read()
            except Exception as e:                             # noqa: BLE001
                print(f"  feedback failed: {e}")
        if feedback:
            print(f"  dismissed {feedback} alert(s) to show recalibration")
            time.sleep(2.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        shot_url = f"{url}/?seat={seat}" if seat else url
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--screenshot={out}", "--window-size=1500,1320", "--virtual-time-budget=9000",
                        shot_url], check=False, capture_output=True, timeout=120)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    ok = out.exists() and out.stat().st_size > 10_000
    print(f"  {'wrote' if ok else 'FAILED'} {out}")
    return ok


def perception_gif(video: Path, out: Path, start_s: float, seconds: float, width: int, fps: int) -> bool:
    """A few seconds of an annotated run as a GIF (no ffmpeg needed)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(int(round(src_fps / fps)), 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * src_fps))
    frames, n = [], 0
    while len(frames) < int(seconds * fps):
        ok, frame = cap.read()
        if not ok:
            break
        if n % step == 0:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).quantize(colors=128))
        n += 1
    cap.release()
    if not frames:
        print(f"  no frames read from {video}")
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)
    mb = out.stat().st_size / 1e6
    print(f"  wrote {out} ({len(frames)} frames, {mb:.1f} MB)")
    if mb > 10:
        print("  (large for a README — lower --gif-width or --gif-seconds)")
    return True


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["png", "gif"], help="generate just one asset")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--speed", type=float, default=40.0)
    ap.add_argument("--until", type=float, default=320.0, help="demo seconds to reach before the shot")
    ap.add_argument("--seat", default="C2", help="seat whose timeline the screenshot shows")
    ap.add_argument("--feedback", type=int, default=3,
                    help="dismiss this many alerts first, so the rule-tuning panel has content")
    ap.add_argument("--video", help="annotated mp4 (default: newest outputs/seats_*.mp4)")
    ap.add_argument("--gif-start", type=float, default=2.0)
    ap.add_argument("--gif-seconds", type=float, default=5.0)
    ap.add_argument("--gif-width", type=int, default=600)
    ap.add_argument("--gif-fps", type=int, default=7)
    args = ap.parse_args()

    if args.only != "gif":
        print("dashboard screenshot:")
        dashboard_png(args.port, args.speed, args.until, DOCS / "dashboard.png", args.seat,
                      args.feedback)
    if args.only != "png":
        print("perception gif:")
        videos = sorted(OUTPUTS.glob("seats_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        video = Path(args.video) if args.video else (videos[0] if videos else None)
        if video is None:
            print("  no annotated video — run: python scripts\\run_seats.py --source clip.mp4 "
                  "--auto-seats 30 --reason --save")
        else:
            print(f"  source {video.name}")
            perception_gif(video, DOCS / "perception.gif", args.gif_start, args.gif_seconds,
                           args.gif_width, args.gif_fps)


if __name__ == "__main__":
    main()
