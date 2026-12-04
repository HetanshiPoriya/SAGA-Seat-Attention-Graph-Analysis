"""P8: does low-light enhancement actually recover students? (spec §17.2 ablation list)

    python scripts\\eval_lowlight.py --source C:\\SAGA_data\\videos\\clip.mp4

Takes real footage, dims it progressively, and counts how many people the pose model finds with and
without CLAHE. A seat the detector cannot see is a seat that is silently unmonitored, so the metric
is detections recovered — not how much nicer the picture looks.

Writes outputs\\p8_eval\\lowlight.md.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUTPUTS, VIDEOS  # noqa: E402
from edge.ingest.enhance import Enhancer  # noqa: E402
from edge.ingest.sources import resolve_model  # noqa: E402
from edge.perception.pose_tracker import PoseTracker  # noqa: E402


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def score(reference, found, thr: float = 0.5) -> tuple[int, int]:
    """(people matched, spurious extras) against the full-brightness detections.

    Counting raw detections is the wrong metric: dimming makes the model hallucinate people in dark
    noise, so "more detections" can mean worse. What matters is whether the students who are really
    there are still found, and how much junk comes with them."""
    used, matched = set(), 0
    for f in found:
        hit = max(((i, iou(f.box, r.box)) for i, r in enumerate(reference) if i not in used),
                  key=lambda kv: kv[1], default=(None, 0.0))
        if hit[0] is not None and hit[1] >= thr:
            used.add(hit[0])
            matched += 1
    return matched, len(found) - matched


def dim(frame: np.ndarray, factor: float) -> np.ndarray:
    """Scale brightness the way a darker room would, then re-quantise to 8 bit — dimming destroys
    tonal resolution, which is the part CLAHE cannot give back."""
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="video file (default: first clip in the data videos folder)")
    ap.add_argument("--frames", type=int, default=12, help="frames sampled from the clip")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--levels", type=float, nargs="*", default=[1.0, 0.5, 0.3, 0.2, 0.12])
    ap.add_argument("--out", default=str(OUTPUTS / "p8_eval"))
    args = ap.parse_args()

    src = args.source or next((str(p) for p in sorted(VIDEOS.glob("*.mp4"))), None)
    if not src:
        sys.exit("no video found — pass --source")
    cap = cv2.VideoCapture(src)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 200
    idx = np.linspace(0, max(total - 2, 1), args.frames).astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        sys.exit(f"could not read frames from {src}")
    print(f"{len(frames)} frames from {Path(src).name}")

    pose = PoseTracker(resolve_model("yolo11n-pose.pt"), imgsz=args.imgsz)
    on = Enhancer("on")
    reference = [pose.detect(f) for f in frames]       # full brightness = the people who are there
    n_ref = sum(len(r) for r in reference)
    print(f"reference: {n_ref} people at full brightness")

    rows = []
    for level in args.levels:
        acc = {"plain": [0, 0], "fixed": [0, 0]}
        light = 0.0
        for f, ref in zip(frames, reference):
            d = dim(f, level)
            light += on.brightness(d) / len(frames)
            for tag, img in (("plain", d), ("fixed", on(d.copy()))):
                m, extra = score(ref, pose.detect(img))
                acc[tag][0] += m
                acc[tag][1] += extra
        rows.append({"level": level, "light": light,
                     "plain": acc["plain"][0], "plain_fp": acc["plain"][1],
                     "fixed": acc["fixed"][0], "fixed_fp": acc["fixed"][1]})
        print(f"  brightness {level:.2f} (mean {light:3.0f}): found {acc['plain'][0]}/{n_ref} "
              f"(+{acc['plain'][1]} spurious) plain -> {acc['fixed'][0]}/{n_ref} "
              f"(+{acc['fixed'][1]}) with CLAHE")

    base = n_ref
    md = [f"# P8 — low-light enhancement\n",
          f"{len(frames)} frames from `{Path(src).name}`, dimmed progressively. "
          f"At full brightness the detector finds {base} people across the sample.\n",
          "Metric: real students found (matched against the full-brightness detections at IoU 0.5), "
          "and spurious extra detections. Counting raw detections would reward the model for "
          "hallucinating people in dark noise.\n",
          "| brightness | mean light | found, plain | spurious | found, CLAHE | spurious |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| x{r['level']:.2f} | {r['light']:.0f} | {r['plain']}/{base} | +{r['plain_fp']} | "
                  f"{r['fixed']}/{base} | +{r['fixed_fp']} |")
    gain = sum(r["fixed"] - r["plain"] for r in rows[1:])
    fp_gain = sum(r["plain_fp"] - r["fixed_fp"] for r in rows[1:])
    md += ["",
           f"**Across the dimmed levels CLAHE finds {gain:+d} real students and "
           f"{fp_gain:+d} fewer spurious detections.** "
           + ("It earns its place in dim rooms; `--enhance auto` applies it only when the measured "
              "frame brightness is low, so bright footage pays nothing.\n"
              if gain > 0 or fp_gain > 0 else
              "On this footage it does not help — it is left on `auto` so it costs nothing when "
              "the room is bright, and the claim is not made.\n")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lowlight.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
