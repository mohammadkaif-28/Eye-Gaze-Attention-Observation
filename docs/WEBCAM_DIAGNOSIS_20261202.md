# Webcam development review — 2 December 2026

The current MPIIFaceGaze ResNet18 is **not reliable enough for five-direction
webcam use**. The developer manually reported 13/39, 14/31 and 13/56 correct
table intervals. These are **interval counts**, not frame accuracy: intervals
have unequal durations and include unavailable/calibration periods. The pooled
reported agreement is 40/126 = 31.75%. Individual reference labels have not yet
been saved, so an independent confusion matrix or duration-weighted accuracy
cannot be calculated from these counts.

## Evidence from saved sessions

| Trial | Source | Table intervals | Processed frames | Duration | Reported correct intervals | Center calibrated |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Live webcam | 39 | 1,575 | 61.455 s | 13 (33.3%) | Yes |
| 2 | Uploaded video | 31 | 746 | 25.095 s | 14 (45.2%) | No |
| 3 | Uploaded video | 56 | 1,273 | 42.621 s | 13 (23.2%) | No |

- No `up` intervals were output in any of the three original sessions.
- Trial 2 produced valid predictions for 24.329/25.095 seconds (96.9%). Poor
  direction agreement therefore cannot be explained by missing tracking alone.
- Trial 1 had 12.850 seconds rejected by the closed-eye/visibility check. Sample
  frames at 27 and 42 seconds show very limited eye visibility; this check was
  not relaxed simply to increase the number of predictions.
- Trial 3 rejected 6.499 seconds because the model crop extended outside the
  image. Crops were not silently clipped or padded, which would change the
  trained input contract.
- Original estimator throughput was about 28–33 FPS for these three sessions;
  live source throughput was 25.6 processed frames/second. These values include
  quality-gated frames. Laptop processing speed is not the main explanation for
  the direction errors shown here.

## Raw prediction replay

Existing recordings were replayed locally with the unchanged checkpoint and
15-degree decision rule. For the live recording, its saved center offset was
applied only after the original calibration completion time (7.639 seconds).
Replaying compressed video is a diagnostic, not an exact reconstruction of live
predictions or a new accuracy evaluation.

- Trial 1, 10–20 seconds: median raw pitch **+9.460 degrees**; saved center pitch
  **-2.029 degrees**. The corrected pitch is approximately **+11.488 degrees**,
  below the 15-degree threshold. This explains why these upward responses are
  labelled `towards camera` by the current rule.
- Trial 2, 15–20 seconds: median raw pitch **+6.576 degrees** and yaw **-9.091
  degrees**. Both are inside the uncalibrated center region. The inspected frame
  at 15 seconds visibly shows upward eye orientation; no measured 3D angle is
  available. This is evidence of a missed upward direction, not a measured
  angular error.
- Center calibration corrects an offset. It does not correct response scale,
  fix missing training coverage or prove that all five classes are separable.

The fixed 15-degree threshold was used for dataset reporting. It has not been
validated as a useful decision boundary for these webcam movements. Changing it
using these recordings makes the recordings **development data**; they must not
then be presented as an untouched final test.

## Dataset limitation confirmed from the prepared manifests

At the existing 15-degree classification rule:

| Split | Center | Left | Right | Up | Down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 18,955 | 2,535 | 1,255 | 0 | 7,235 |
| Validation | 2,867 | 370 | 50 | 0 | 378 |
| Test | 1,355 | 565 | 5 | 0 | 916 |

These are direction bins of continuous regression labels. Zero `up` bins does
not mean all pitch values are nonpositive. Nevertheless, the 7.40-degree test
error did not establish performance on upward gaze or a balanced five-direction
webcam task. Additional training epochs on the same distribution are not a
demonstrated solution.

## Application changes in this review

- The session summary now distinguishes processed frames from table intervals
  and explicitly shows center-calibration state and threshold.
- The live status displays raw and center-relative yaw/pitch. Rejected frames
  clear old angles instead of displaying a stale estimate.
- Recorded videos can use an explicitly selected, known center-only interval.
  This option is **off by default**. At least four seconds are required. Earlier
  frames and the entire selected interval remain unscored; analysis stops with
  a clear error if calibration does not finish before subsequent observations.
- `evaluate_webcam.py` now includes raw/relative angles in its per-frame CSV.

The checkpoint, decision threshold and visibility gates are unchanged. These
changes improve diagnostics and calibration consistency; an accuracy improvement
has **not** yet been measured. Close/restart the app to load them:

```powershell
cd "C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation"
.\.venv\Scripts\python.exe "C:\workspace\eye-gaze-mpii-20261202\scripts\run_local_mpii.py" --app-root .
```

For an uploaded video, enable the center-only interval only if its actual
timestamps are known from review. Do not assume the first five seconds are center
or reuse a live session's offset for a different camera/recording.

## Next measurement

Use the three existing recordings for development. Save independent expected
direction intervals, including clear up/down/left/right/center holds and transition
gaps. Left/right mean the **unmirrored image's** left/right, not automatically the
participant's left/right. Eye-hidden frames remain unavailable.

Collect a separate center/five-direction development recording to measure the
response ranges and overlap. Fit any direction boundaries on that development
recording only, reject calibration if the direction ranges overlap too much, and
freeze the resulting configuration. Then evaluate a new recording with each
direction represented, excluding calibration and transitions. Report per-class
recall, confusion matrix, duration-weighted agreement and unavailable rate.
If the model responses cannot separate the directions, proceed to a Kaggle
experiment with verified upward/horizontal coverage and matched preprocessing;
do not promise that a dataset switch or more epochs will solve it.

Detailed replay CSVs remain local under `runs/webcam_diagnosis_20261202/`; no
participant images or videos are included in this repository report.

Verification: all 34 automated tests passed, including calibration-window
exclusion, failed calibration, stale-angle clearing and the GUI worker. An
offscreen GUI check passed without opening the camera. The deployed checkpoint
SHA256 remains `97bd6ae6c1d66521a140f4798f56379bdd1fa5c93a3d2b3ced8c6087fa52dd19`.
These are software checks, not a measurement of improved gaze accuracy.
