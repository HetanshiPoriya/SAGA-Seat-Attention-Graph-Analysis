# SAGA — Seat Attention Graph Analysis

**Exam-hall monitoring that models *who looks at whom*, not just who moves — and never stores a face.**

Most cheating-detection work classifies each student in isolation: *is this person turning their
head too much?* But offline exam misconduct is **relational** — you copy *from someone*, signal *to
someone*, pass a chit *to someone*. SAGA treats the hall as a graph of seats, projects each
student's head direction onto the seat plan, and builds a live **Seat Attention Graph**:

> "B4 looked toward B3's desk 4× (avg 1.2 s) in 2 minutes; B3 is not reciprocating."

Identity is the seat label. No face recognition, no biometric templates, and the only video that
reaches disk is a short evidence clip with every face mosaiced.

![Invigilator dashboard](docs/dashboard.png)

*Live dashboard: hall map with attention arrows, a chit transfer detected between C2 and C3, and
alert cards that state their reasons and name the related seat. Every alert can be confirmed,
dismissed or marked unsure, and that feedback is stored.*

![Perception layer](docs/perception.gif)

*Pose → tracking → seat locking → per-seat head angle, on CPU. **Faces are masked in the frame
itself** (`--blur-video`), using the same code path as the evidence clips — the pose model reads the
clean frame, everything displayed or saved is already anonymised.*

---

## What it does

| layer | what happens |
|---|---|
| **Perception** | YOLO11n-pose + BoT-SORT → 17 keypoints per student; geometric head yaw/pitch from the ear/eye triangles (no separate gaze model) |
| **Seats** | 4 clicked corners → homography → seat grid, or an automatic pseudo-map; a seat keeps its label through tracker ID switches |
| **Baseline** | each seat's own median/MAD over the first minutes, then frozen so nobody can "train" the system by misbehaving later |
| **Rules** | explainable YAML rules over baseline z-scores — every alert says *why*, in plain language |
| **Seat Attention Graph** | desk-level glances become directed edges; one-way copying, mutual orientation, attention hubs |
| **Objects** | phone / paper-chit detection tied to a *hand*, and objects that move between two seats |
| **Evidence** | 30 s rolling RAM buffer; on an alert, a short clip with faces mosaiced and skeletons drawn |
| **Learned layer** | a GRU trained only on normal behaviour; it can strengthen or damp a rule, never alert alone. **Measured and left disabled** — see below |
| **Human feedback** | confirm / dismiss on the dashboard retunes that rule's weight — bounded to ×0.4–×1.3, so feedback can quiet a rule but **never switch one off** |
| **Robustness** | a camera that drops frames is retried and reopened instead of ending the session; CLAHE kicks in only when the room is measurably dim |

## How it fits together

```mermaid
flowchart LR
    CAM[Camera] --> POSE[YOLO11n-pose + BoT-SORT<br/>17 keypoints, track ids]
    POSE --> SEAT[Seat locking<br/>homography or auto map]
    POSE --> HEAD[Geometric head pose<br/>yaw / pitch from ear+eye triangles]
    POSE --> OBJ[Object detector<br/>phone / chit near a wrist]
    SEAT --> FEAT[Per-seat features]
    HEAD --> FEAT
    OBJ --> FEAT
    FEAT --> BASE[Per-seat baseline<br/>median/MAD, then frozen]
    BASE --> RULES[YAML rules<br/>explainable, sandboxed]
    BASE --> SAG[Seat Attention Graph<br/>who looks at whom]
    BASE --> GRU[GRU on 2 s windows<br/>trained on normal only]
    RULES --> RISK[Risk score<br/>decay + observability]
    SAG --> RISK
    GRU -. scales weights, never alerts .-> RISK
    RISK --> DASH[Dashboard<br/>hall map, reasons, feedback]
    RISK --> EV[Evidence clip<br/>faces masked, audited]
    DASH -. confirm / dismiss .-> TUNE[Rule tuning<br/>bounded x0.4-x1.3]
    TUNE -. retunes .-> RULES
```

Raw frames never leave the machine: only keypoints and features flow onward, and the single
exception — a short evidence clip — is masked before it is written.

## Results

Measured by **behaviour injection**: known misconduct is injected into normal sessions at known
times, so recall and false alarms can be counted exactly. Headline tier = synthetic class + real
detector jitter sampled from 14 real clips.

| metric | result |
|---|---|
| behaviours detected | **0.93** |
| correct partner seat named (copying / collusion / chit pass) | **1.00** attribution, 0 reversed |
| phone-in-lap, object-in-hand, chit-pass | **1.00** detected and alerted |
| false alerts on students who did nothing | **0.63 / student-hour** |
| object detector (fine-tuned YOLO11n) | phone AP@50 **0.81**, chit **0.64** |
| low light (×0.12 brightness) | **60/60 students still found**; phantom detections cut from +17 to +3 by CLAHE |
| throughput | ~5 FPS pose, ~3 FPS with objects, CPU-only laptop |

Every number above is reproducible from the repo:

```powershell
python scripts\simulate.py        # behaviour detection + false alarms
python scripts\eval_objects.py    # object detector, incl. full-frame vs hand-ROI
python scripts\eval_temporal.py   # rules alone vs rules + learned layer
python scripts\eval_lowlight.py   # low-light enhancement
```

**What these numbers are not.** No real exam footage has ever been through this system — the
behaviour numbers come from injection into synthetic and stock-video tracks, and the detector is
measured on its own dataset's test split. Two findings that went *against* the original design are
documented rather than buried:

- The hand-ROI object detection idea (crop around the wrists instead of the whole frame) **lost**
  when measured: F1 0.41 vs 0.74 full-frame. It is marked unproven in the docs.
- The first detector trained with `phone` and `chit` labels silently swapped, because the training
  framework resolves a linked directory back to the original labels. It is caught now by a check
  that fails loudly, and the corrected numbers are the ones above.

- The learned temporal layer (P7) was built, evaluated against the rules alone, and **switched
  off**: it removed ~3 false alerts across 6.4 clean student-hours but silenced 19% of genuine
  behaviours. Shipping it would have looked better on paper (precision 0.56 → 0.68) and been worse
  in practice.
- Low light does **not** hide students (60/60 found at 12% brightness) — it makes the detector
  *invent* them. That inverted the point of the feature: CLAHE is kept because it removes 43 of 46
  phantom detections, not because it recovers anyone.

**The recurring lesson, three times over: a number that moves is not the number that matters.**
Face masking "failed" under variance, which a mosaic preserves by design. The temporal model
"passed" on recall while suppressing a quarter of the alerts. CLAHE "lost 43 detections" that were
phantoms. Each time the code was fine and the *measurement* was wrong.

See [docs/FINDINGS.md](docs/FINDINGS.md) for all twelve findings, with the numbers behind each.

## Try it

```powershell
python scripts\demo.py --check     # is this machine ready? (weights, webcam, imports)
python scripts\demo.py             # webcam + dashboard + clips, one command
python scripts\dashboard.py --demo # no camera needed: scripted 15-seat class
```

Then open <http://127.0.0.1:8000>. Afterwards:

```powershell
python scripts\report.py           # post-exam report, including the alerts you dismissed
python scripts\retention.py --days 30 --dry-run   # evidence clip retention
```

## Project status

Built phase by phase; each phase was evaluated before the next began.

| phase | | notes |
|---|---|---|
| P0–P1 pose, seats, head angle | done | seat labels survive tracker ID switches |
| P2 baselines + rules | done | explainable YAML, sandboxed expressions |
| P3 dashboard | done | FastAPI + WebSocket, no build step |
| P4 Seat Attention Graph | done | the headline idea: who looks at whom |
| P5 objects + transfer | done | detector trained; does not transfer to unseen cameras yet |
| P6 evidence + privacy | done | masking verified by colour-count, not variance |
| P7 temporal model | done | **measured, left disabled** — it silenced real alerts |
| P8 robustness | partial | camera dropouts + low light done; fairness table not done |
| P9 polish | partial | feedback loop, demo, report done; Docker not done |

**Known gaps, stated plainly:** no real exam footage has ever been processed, so the false-alarm
rate comes from injection into synthetic and stock-video tracks; the object detector is weak on
cameras it was not trained on; the dashboard has no authentication; MinIO and PostgreSQL from the
design are stood in for by a local folder and SQLite.

## Credits and data

- Classroom footage in the demo images: free stock clips from [Pexels](https://www.pexels.com)
  (Pexels licence). Not redistributed in this repo.
- The object detector is fine-tuned from a Roboflow Universe dataset, *Cheating Detection System
  University Dataset 2* (CC BY 4.0). Datasets are not redistributed here; see
  `scripts/train_objects.py` for the conversion and training steps.
- Pretrained weights: Ultralytics YOLO11 (AGPL-3.0) — note that using Ultralytics weights has
  licence implications for closed-source redistribution.

## Stack

Python · PyTorch · Ultralytics YOLO11 · OpenCV · FastAPI + WebSocket · SQLite · NumPy · pytest
(33 tests). CPU-only throughout — no GPU required.

---

## Setup (Windows, PowerShell, Python 3.13)

```powershell
cd "C:\SAGA — Seat Attention Graph Analysis"
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

Datasets live **outside** the repo in `C:\SAGA_data\` (override with `$env:SAGA_DATA`).

## P-1 — Data

```powershell
python scripts\inspect_d1.py                                        # Kaggle copy (images only)
python scripts\inspect_d1.py --root C:\SAGA_data\smart_invigilator   # labelled Roboflow copy
```

## P0 — Pose + tracking

```powershell
python scripts\run_pose.py                                  # webcam
python scripts\run_pose.py --source C:\path\to\clip.mp4 --save
```

Keys: `q`/`Esc` quit · `space` pause · `b` toggle boxes.

## P1 — Seats

```powershell
# 1. calibrate: click FRONT-LEFT, FRONT-RIGHT, BACK-RIGHT, BACK-LEFT of the desk area
python scripts\calibrate.py --source 0 --rows 1 --cols 3            # -> outputs\calib\webcam.json
# 2. run with seat locking + per-seat head pose (+ features CSV)
python scripts\run_seats.py --source 0 --calib outputs\calib\webcam.json

# no clicking: pseudo seat map from the first N frames (for classroom videos)
python scripts\run_seats.py --source clip.mp4 --auto-seats 60 --save

# D1 posture evaluation (needs the labelled dataset)
python scripts\eval_d1.py --root C:\SAGA_data\smart_invigilator   # -> outputs\d1_eval\report.md
```

Head pose is in image terms: `y+` = face turned to image-right, `p-` = looking down.

## P2 — Baseline, rules, risk

```powershell
# live: sit normally during the baseline, then try glancing sideways / hands under the desk
python scripts\run_seats.py --source 0 --auto-seats 30 --reason --calib-seconds 30

# replay a saved recording through the reasoner (try other rules/config without re-recording)
python scripts\replay.py --features outputs\features_webcam_....csv --calib-seconds 60

# evaluation by behaviour injection -> outputs\p2_eval\report.md + sweep.png
python scripts\simulate.py                                   # synthetic class (pipeline test)
python scripts\simulate.py --features outputs\features_....csv  # REAL normal recording (≥ 6 min)
```

Rules are plain YAML in [reasoner/rules/rules.yaml](reasoner/rules/rules.yaml); thresholds and the
baseline length in [reasoner/config.yaml](reasoner/config.yaml). Seat colours: grey-white =
calibrating, green / amber / red = risk level, dark grey = coverage gap. Events and alerts are
stored in `outputs\saga.db` (SQLite; same tables as the planned Postgres schema).

## P3 — Dashboard

```powershell
python scripts\dashboard.py --demo                       # scripted 15-seat class, no camera needed
python scripts\run_seats.py --source 0 --auto-seats 30 --dashboard --calib-seconds 30   # live webcam
python scripts\run_seats.py --source C:\SAGA_data\videos\clip.mp4 --auto-seats 45 --dashboard
```

Open http://127.0.0.1:8000 — hall map (risk colours, Seat Attention Graph arrows), alert feed with
reasons and Confirm / Dismiss / Unsure (stored for recalibration), per-seat timeline against the
student's own baseline band. Local-only (127.0.0.1); single static page, no build step (the spec's
React stack can replace it later without changing the API: `/api/state`, `/api/alerts`,
`/api/alerts/{id}/feedback`, `/api/seats/{seat}/timeline`, `/api/health`, `/ws`).

## P4 — Seat Attention Graph

Built into the reasoner ([reasoner/sag.py](reasoner/sag.py), settings under `sag:` in
[reasoner/config.yaml](reasoner/config.yaml)). Desk-level glances become directed edges
`seat → neighbour on that side`; patterns: `COPYING_ONE_WAY` (i → j repeatedly, j not looking
back), `MUTUAL_ORIENTATION` (i ⇄ j within 5 s, twice), `ATTENTION_HUB` (≥ 3 seats toward one
seat; informational). Evaluate with `python scripts\simulate.py` (tiers: synthetic, synthetic +
real detector jitter, real-track bootstrap stress test; with vs without SAG).

## P5 — Objects + interaction

```powershell
# live, with hand/lap-ROI object detection (COCO weights: phone, book, bottle)
python scripts\run_seats.py --source 0 --auto-seats 30 --objects --reason --calib-seconds 30

# with the fine-tuned detector (adds chit = paper note). Trained on close-ups, so it needs a WIDER
# hand ROI than COCO — or run it on the whole frame, which scored better on the labelled test split:
python scripts\run_seats.py --source 0 --auto-seats 30 --objects --obj-model models\objects_pc.pt ^
                            --obj-roi-k 4.0 --obj-conf 0.2 --dashboard

# train that detector from one or more Roboflow YOLO exports (merged under one class list)
python scripts\train_objects.py --data C:\SAGA_data\exam_objects --classes phone chit --epochs 18 --imgsz 320
python scripts\train_objects.py --data C:\SAGA_data\exam_objects C:\SAGA_data\exam_cheating --epochs 30

# measure it: precision/recall per class, hand-ROI vs full frame, at several thresholds
python scripts\eval_objects.py  --data C:\SAGA_data\exam_objects --split test --model models\objects_pc.pt ^
                                --roi-k 4.0 --conf-sweep 0.1 0.25 0.4
python scripts\eval_objects.py  --count-only --data C:\SAGA_data\smart_invigilator\valid\images  # no labels
```

**Detector scale matters more than it looks.** `--obj-roi-k` (hand ROI width in shoulder widths) has to
match the scale the weights were trained at: 1.4 for COCO `yolo11n.pt`, ~4.0 for `models\objects_pc.pt`
(trained on close-ups where objects fill ~4% of the frame). At 1.4 the fine-tuned model detects
*nothing* — the object is 3× larger in the crop than anything it saw. Measured results are in
`outputs\objects_eval*\`; on our only labelled set, **full-frame beat hand-ROI** (F1 0.74 vs 0.41),
so the hand-ROI idea from spec §6.6 is currently unproven — it was designed for wide hall cameras,
which we have no labelled data for.

Objects are detected **inside wrist and lap ROIs** taken from the pose keypoints
([edge/perception/objects.py](edge/perception/objects.py)), not in the whole frame, so a phone that
is 20 px wide in a CCTV frame fills a useful part of a crop. Interaction features
([edge/perception/interaction.py](edge/perception/interaction.py)) say whose hand the object is in,
how close it is (`obj_dist`, shoulder widths) and whether it is below desk level (`obj_below`) —
presence alone never alerts. Rules `OBJECT_IN_USE` and `PHONE_IN_LAP` live in the YAML; passing an
object from one seat to a neighbour is `CHIT_TRANSFER`
([reasoner/transfer.py](reasoner/transfer.py), settings under `transfer:` in the config), which
names both seats and is drawn as a dashed red arrow on the dashboard map.

Object detection costs one nano forward pass per ROI, so it runs every `--obj-every` frames
(default 3 → 3–5 fps, as the spec wants) while pose keeps its own rate.

## P6 — Evidence clips + privacy

```powershell
# live, with evidence capture: a short face-masked clip is cut for every alert
python scripts\run_seats.py --source 0 --auto-seats 30 --evidence --dashboard --calib-seconds 30

# see what a clip looks like before trusting it with real footage (cuts one, alert or not)
python scripts\run_seats.py --source clip.mp4 --auto-seats 30 --evidence --evidence-sample-at 10

# retention: delete clips past the window (schedule it, or it runs once at --evidence startup)
python scripts\retention.py --days 30 --dry-run
python scripts\retention.py --days 0 --yes          # end of exam: delete everything
```

Raw video is held **only in RAM** — a rolling 30 s buffer (`--evidence-seconds`), JPEG-encoded,
~20 MB. Nothing reaches the disk until an alert asks for a clip, and what is written has already
been through the privacy filter: every face in the frame is **mosaiced** (not Gaussian-blurred — a
blur is invertible, block averaging is not), with the face region taken from the pose keypoints,
since SAGA never detects or recognises faces. The skeleton is drawn on top, and playback speed is
taken from the real capture rate so the clip does not misrepresent how long a behaviour lasted.

Alerts fire mid-behaviour, so the cutter waits for the post-roll and cuts afterwards
(`--evidence-pre` 5 s, `--evidence-post` 3 s). Clips are listed in the `evidence_clip` table, served
only through `/api/clips/{id}`, and **every view is written to the `clip_view` audit table**.
Deleted clips stop being served. `--no-blur` exists for local debugging and should never be used for
anything that leaves the machine.

## P7 — Temporal model (built, measured, disabled)

```powershell
python scripts\train_temporal.py --sessions 5 --epochs 12   # normal behaviour only, no labels
python scripts\eval_temporal.py --seeds 8                   # rules alone vs rules + model
```

A 2-layer GRU learns to predict the next feature vector of a *normal* student; anything it cannot
predict is "surprising". It never alerts on its own — structurally, not by configuration: it can
only scale the weight of events the rules already produced, and with no model loaded the multiplier
is exactly 1.0. Training uses seeds 100+, evaluation seeds 0+, so the two never overlap.

It is **off** (`temporal.enabled: false`): across 6.4 clean student-hours it removed ~3 false
alerts while silencing 19% of genuine behaviours. Running `eval_temporal.py` regenerates that
comparison into `outputs\p7_eval\report.md`; the conclusion is written up in
[docs/FINDINGS.md](docs/FINDINGS.md).

## P8 — Robustness

```powershell
python scripts\run_seats.py --source 0 --auto-seats 30 --enhance auto --camera-gap 30
python scripts\eval_lowlight.py            # measures what CLAHE actually does
```

`--enhance auto` (the default) measures frame brightness and applies CLAHE only in a dim room.
A live camera that stops delivering frames is retried and reopened for `--camera-gap` seconds
before the run ends, so a USB hiccup becomes a visible coverage gap instead of a stopped session;
a video file that ends still just ends.

## P9 — Feedback, demo and reporting

```powershell
python scripts\demo.py --check    # readiness: weights, imports, webcam
python scripts\demo.py            # the whole system, one command
python scripts\report.py          # post-exam report (includes dismissed alerts)
python scripts\retention.py --days 30
```

Confirm / dismiss on the dashboard retunes that rule's weight, with limits that matter: bounded to
×0.4–×1.3, nothing moves until a rule has three verdicts, every verdict is logged with a timestamp,
and `reset()` undoes it. **Feedback can quiet a rule; it can never switch one off** — otherwise an
invigilator having a bad day could blind the system. Adjustments are visible in the dashboard's
rule-tuning panel. Tuning state lives in `outputs/rule_tuning.json`; delete it to undo everything.

Tests: `python -m pytest -q`

## Layout

```
config.py                       paths (data root outside repo)
edge/ingest/                    sources.py (open webcam/video, weights location),
                                source.py (camera that survives dropouts), enhance.py (low-light CLAHE)
edge/perception/                pose_tracker.py (YOLO pose + BoT-SORT), botsort.yaml,
                                head_pose.py (geometric yaw/pitch + torso features),
                                objects.py (hand/lap-ROI detector + object tracker),
                                interaction.py (hand-object features per seat)
edge/calibration/               seatmap.py (grid homography / auto seats), seat_lock.py
edge/evidence/                  buffer.py (rolling RAM frames), privacy.py (keypoint face mosaic),
                                clips.py (deferred cutter + retention)
edge/viz.py                     overlay drawing
reasoner/                       baseline.py (per-seat median/MAD, rolling recent direction),
                                rules/ (safe YAML rule engine), sag.py (Seat Attention Graph),
                                transfer.py (object passed between seats), risk.py,
                                temporal.py (learned layer, never alerts alone),
                                feedback.py (confirm/dismiss retunes rule weights),
                                store.py (SQLite + feedback), reasoner.py (+ despike filter)
api/                            live.py (shared hall state), app.py (FastAPI + WebSocket), static/index.html
ml/datasets/                    cctv_exam.py (D1 loader), objects.py (YOLO export -> SAGA classes)
ml/injection/                   session.py (real CSV / synthetic class), inject.py (behaviours + ground truth),
                                bootstrap.py (real-track bootstrap, real detector jitter)
ml/eval/                        d1_posture.py, injection_eval.py (recall, FA/student-hour, sweeps)
ml/temporal/                    features.py (2 s windows), model.py (GRU forecaster + calibration)
scripts/                        demo, run_seats, calibrate, dashboard, report, retention,
                                simulate, eval_objects, eval_temporal, eval_lowlight, eval_d1,
                                train_objects, train_temporal, make_assets, replay, run_pose, inspect_d1
docs/                           FINDINGS.md (what was measured, including the inconvenient results)
tests/                          core regression tests (pytest)
models/  outputs/               weights / generated files (gitignored)
```
