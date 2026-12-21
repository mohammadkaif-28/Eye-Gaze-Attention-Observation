# Gaze and eye-opening experiments · 21 December 2026

## Recording protocol and scoring

ResNet18 ONNX FP32 ran on the laptop CPU with the landmark-based face crop, the experimental one-eye policy and a 15-degree direction threshold. The standard one-eye check requires at least 2.5 pixels of eyelid opening in a qualifying eye. The offline replay changed only that aperture cutoff to 2.0 px. The width and opening-ratio rules, calibration procedure and timeline confirmation rule were retained.

Durations are intersections between machine intervals and reviewed or scheduled time windows. Calibration is excluded. A repeat export of the same video counts once. Each recording below is a development case.

| Recording or segment | Evidence and result |
| --- | --- |
| Previously missed upward hold | 7–11 s: all 120 frames were classified towards camera. Median calibrated pitch +4.91 degrees (range +1.64 to +6.24). Confirmed lens-facing at 13–16 s: median -5.62 degrees. The miss occurred before timeline smoothing. |
| Repeated upward holds | Using participant-supplied times, correct labels covered 29.54/31.00 s (95.3%), including 11.37/12.00 s up. Scoring interpreted the second return to lens as 27–31 s and excluded calibration, the unlabelled 7–8 s gap and the tail after 37 s. |
| Fresh participant, 35-second cue sequence | 8.20/10 s up and 12.49/15 s lens-facing matched the schedule. Overall cue agreement was 22.88/30 s. Cues can precede actual gaze changes. |
| Participant-confirmed open-eye downward gaze, 17–20 s | At 2.5 px, 93/179 overlapping frames failed the absolute opening check. All 93 passed the width and ratio checks in both eyes. Of the remaining 86 frames, 55 raw predictions were down and 31 were towards camera. Timeline confirmation further reduced reported down time. |

## Paired cutoff results

| Labelled window | Reported outcome | 2.5 px | 2.0 px |
| --- | --- | ---: | ---: |
| Open eyes looking down, 3.00 s | Correct down | 0.71 s | 1.29 s |
| Same window | Incorrect towards camera | 0.00 s | 1.39 s |
| Same window | Unavailable | 2.29 s | 0.32 s |
| Separate recording, clearly closed portions of six closures | Gaze reported during closed eyes | 0.00/3.00 s | 0.00/3.00 s |

The closed-eye replay used a 0–4 s calibration interval. Visual review of 21–31 s identified the following clearly closed intervals (rounded seconds): 21.96–22.36, 23.33–23.96, 24.96–25.53, 26.83–27.10, 28.53–29.06 and 30.29–30.89. Transitional frames were excluded. No direction was reported in those intervals at either the raw or timeline stage.

## Reproduce a comparison locally

From the project root, use a completed one-eye GUI export with recorded center calibration, its original video and its model checkpoint available at the paths in the export. Replace the example report path and times with the labelled interval for that recording.

```powershell
.\.venv-onnx\Scripts\python.exe scripts\compare_eye_cutoff.py "C:\path\to\baseline.json" --label 17 20 down
```

For a separate blink recording, supply its own baseline export and repeat the `--label START END closed` option for each visually verified closure. The script compares the saved GUI intervals with an in-process 2.0 px replay and prints seconds by direction. The demo reference remains 2.5 px. Source videos, identifiable frames and individual session exports are kept local.

## Team handoff

The preliminary Homefy code review found the same face-landmarker model file in both projects. Homefy exposes landmark pixel coordinates and uses a one-face configuration. The gaze application checks for a second face and rejects ambiguous frames. The next integration experiment is independent playback on the same labelled videos with aligned timestamps, followed by a comparison of eyelid events, gaze availability and incorrect directions. Shared-detector implementation and target-device benchmarks remain pending.
