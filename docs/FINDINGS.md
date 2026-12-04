# Findings — including the ones that went against the design

Things measured during this project that changed a decision, plus the bugs that were worth the
scar tissue. Kept because a project where everything worked first time is a project that was not
measured carefully.

**The recurring lesson, learned three separate times below: a number that moves is not the same as
the number that matters.** Face masking "failed" under variance, which a mosaic preserves by
design. The temporal model "passed" on recall while quietly suppressing a quarter of the alerts.
Low-light enhancement "lost 43 detections" that turned out to be phantoms. Each time the first
metric was the convenient one, and each time it pointed the wrong way.

---

## 1. The hand-ROI idea lost, and is marked unproven

**The design said:** a phone is 15–20 px in a wide hall frame, so run the detector on small crops
around each student's wrists and lap instead of the whole frame — the object fills more of the crop
and should be easier to find.

**The measurement:**

| mode | phone P / R | chit P / R | overall F1 |
|---|---|---|---|
| full frame | 0.95 / 0.74 | 0.71 / 0.53 | **0.741** |
| hand ROI, matched scale | 0.50 / 0.59 | – / 0.00 | 0.410 |

Hand-ROI roughly doubled the phone false positives and found no paper at all.

**Why it is not a disproof either.** The only labelled data available is close-up staged photos,
where objects are already 52 px and full-frame detection has no difficulty. The idea was designed
for the opposite case — a wide hall camera — and nobody has labelled wide-hall footage here. So the
claim is recorded as **unproven**, the code keeps both paths, and the README does not claim the
benefit.

## 2. ROI width is a parameter, not a constant — and a wrong value yields *silence*

With the fine-tuned detector at the original fixed ROI width, the system detected **nothing**:

| ROI width (shoulder widths) | detections out of 49 labelled objects |
|---|---|
| 1.4 (tuned for COCO weights) | **0** |
| 2.5 | 6 |
| 4.0 | **23** |
| 6.0 | 22 |

Coverage was never the problem — the ROIs contained 82% of labelled objects. **Scale** was: objects
occupy ~4% of the frame in the training photos but ~13% inside a tight wrist crop, so the detector
was shown things three times larger than anything it learned. The width is now a CLI parameter that
must match the scale the weights were trained at, and that requirement is documented at the flag.

## 3. A silent label swap that produced a confident, wrong model

The first object detector trained with `phone` and `chit` **swapped for the entire run** and
reported a healthy mAP50 of 0.609.

**Cause.** The training framework calls `.resolve()` on the image directory before deriving label
paths. The dataset converter had linked the images with a *directory junction*, so resolution
followed the link back to the source dataset and read its **original** label files — the original
class order (`Cheat Slip`=0) while the config declared ours (`phone`=0).

**How it surfaced.** Every test image labelled *phone* was predicted `chit` at 0.54–0.74
confidence. A model that is confidently wrong in a consistent direction is a labelling bug, not a
weak model.

**Fixes.** Images are mirrored with **per-file hard links** (real directory entries, so `.resolve()`
stays put, no disk cost), and `verify_layout()` runs after every dataset preparation and raises if
the trainer would read any label file other than ours.

**Cost of the bug:** a 1 h 9 min training run, plus a reported result that had to be retracted —
`chit 0.773 / phone 0.528` was actually `phone 0.773 / chit 0.528`. Paper is the harder class, as
the literature says; the original claim had it backwards.

## 4. The obvious way to verify face masking is the wrong way

Evidence clips mosaic every face. Two natural metrics both said masking had **failed**:

| metric | reading on real faces | verdict |
|---|---|---|
| std-dev over the head box | 80–92% of "detail" remains | **wrong instrument** — a mosaic preserves coarse hair-vs-background contrast by design |
| high-frequency energy | 27–72% remains | **wrong instrument** — counts the mosaic's own block edges as detail |
| **distinct colours in the masked centre** | **16** (heads 64–302 px) | the pixels are block-constant: the information is gone |

The regression test asserts the colour-count property (400 → ≤25) and carries a comment warning
against the variance check, so a future change cannot weaken the masking and still show green.

A mosaic is used rather than a Gaussian blur deliberately: a blur is a convolution and partially
invertible; block averaging discards the information.

## 5. An evidence clip that plays at the wrong speed is misleading evidence

The clip writer used a fixed 10 fps regardless of capture rate, so a 30 fps source played at
one-third speed. For ordinary video that is cosmetic. For *evidence* it is not: an invigilator
judging "how long did they look at the neighbour's paper?" would be misled by the tool. Playback
rate is now derived from the buffered frame timestamps.

No unit test would have caught this — the frames, the masking and the file were all correct.

## 6. A false-alarm metric that was not comparable across versions

Adding two behaviours to the evaluation made the false-alarm rate appear to triple (0.44 → 1.28 per
student-hour). Nothing had regressed. The metric counted **later alerts on seats that had been given
a behaviour**, whose risk score was still decaying minutes afterwards, so a later ordinary glance
re-crossed the threshold and was scored as a false alarm. More injected behaviours meant more such
seats.

The reported metric is now `clean_alerts_per_student_hour` — alerts on seats that were **never**
injected, i.e. the actual question "would a normal student be flagged?". It was unchanged by the
new features: 0.63 / student-hour.

## 7. Real detector noise is nothing like synthetic noise

Measured on real tracks, head-angle jitter is heavy-tailed: 1% of frames move >17°, in spikes of
0.1–0.6 s. Gaussian assumptions produced 9.8 false alerts per student-hour on real tracks. A causal
median filter over 1 s brought that to 0.75 without blunting real glances, which last ≥0.6 s.

Separately, students seen side-on get a fixed ±75° "profile" yaw from the geometric head-pose
estimator, which flipped sign and looked exactly like rapid glancing. Seats whose baseline is
mostly profile views are now excluded from glance rules rather than being allowed to generate
nonsense.

## 8. An evaluation split that leaked

The posture dataset's filenames are video frame numbers. A random train/test split puts frame 1041
in train and 1042 in test — near-duplicate images — which inflated macro-F1 to 0.75–0.84. Grouped
cross-validation over blocks of 200 consecutive frames gives the honest number: **0.60**. The
inflated figures are recorded as not reportable.

## 9. The learned layer is constrained in code, not in configuration

The design says the temporal model must never alert on its own. That is enforced structurally: the
model can only scale the weight of events the *rules* already produced, and its only independent
output carries weight 0. With no model loaded the multiplier is exactly 1.0, so disabling it cannot
change a rule decision. A configuration flag would have been easier to get wrong.

## 10. The learned temporal layer was built, measured, and switched off

A 2-layer GRU trained on normal behaviour only (153k windows), scoring how surprising each 2 s
window is, used to scale the weight of rule events. Evaluated on sessions it had never seen
(training seeds 100+, evaluation seeds 0+), 8 sessions x 15 seats x 15 min:

| | recall | alert recall | clean false alerts / student-h | precision |
|---|---|---|---|---|
| rules only | 0.938 | 0.738 | 0.469 | 0.557 |
| rules + temporal | 0.938 | **0.550** | 0.000 | 0.682 |

It removed ~3 false alerts across 6.4 clean student-hours and silenced **19% of genuine
behaviours** on the way. Precision rose — but precision always rises when alerts are suppressed,
which is exactly why it is the wrong headline metric here. The layer stays `enabled: false`.

Two process notes, both mistakes worth keeping:

- **The first version of the pass rule printed ENABLE.** It checked `recall` (did the rule fire)
  but not `alert_recall` (did it reach the invigilator). A detection nobody sees is a miss. The
  rule now checks both, and refuses to give any verdict below 6 clean student-hours.
- **The first result was one alert.** At 3 sessions there were only 1.8 clean student-hours, so
  "0.556 -> 0.000 false alerts" was a single event. The script now reports "underpowered" instead
  of a verdict at that scale.

Scoring every seat on every frame also cost 10-20x the entire rule stack; at ~2 Hz
(`score_every: 5`) the measurement is unchanged and sessions run 5x faster.

## 11. Darkness does not hide students — it invents them

The expectation behind low-light enhancement (P8) was that a dim room makes the pose model lose
small and distant students, and that CLAHE would bring them back. Measured on real footage dimmed
progressively, with the full-brightness detections as the reference:

| brightness | real students found | phantom detections, plain | phantom, with CLAHE |
|---|---|---|---|
| x1.00 | 60/60 | +0 | +0 |
| x0.50 | 60/60 | +0 | +0 |
| x0.30 | 60/60 | **+14** | +0 |
| x0.20 | 60/60 | **+15** | +0 |
| x0.12 | 60/60 | **+17** | +3 |

**Not one real student was lost, even at 12% brightness.** What darkness produces is *phantom
people* conjured from sensor noise — and CLAHE removes 43 of the 46.

That is worth keeping for reasons that are not cosmetic: the automatic seat-map builder would
create seats for students who do not exist, the tracker churns ids between real and phantom
detections, and the invigilator sees occupied seats in empty space.

The first version of this measurement counted raw detections and concluded CLAHE **lost** 43 —
the exact opposite — because more detections scored as better. The claim in the docs is now the
one the data supports: CLAHE suppresses false detections in dim rooms; it does not recover lost
students, because none were lost.

## 12. Known limitations, stated plainly

- **No real exam footage has been processed.** Every behaviour number comes from injection into
  synthetic sessions or stock-video tracks. The true false-alarm rate in a real hall is unknown.
- **The object detector does not transfer.** It is good on its own dataset (phone AP50 0.81) and
  weak on exam footage it was not trained on (an object found in 9 of 60 unseen frames). This is a
  data limitation: 3,379 stock-style close-ups cannot teach classroom-camera appearance.
- **Mutual orientation is the weakest rule**, varying 0.67–0.92 between evaluation runs.
- **No access control.** The dashboard binds to localhost and is unauthenticated — adequate for a
  single machine, not for deployment.
- **Object storage and the production database** are a local folder and SQLite, standing in for the
  MinIO + PostgreSQL the design specifies. The schemas match so the swap is mechanical.
