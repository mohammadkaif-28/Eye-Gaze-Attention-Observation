# Fresh 87.98-second recording review - 3 December 2026

This is the first separate recording reviewed after freezing the experimental eye policy and 10-degree threshold. No settings or weights were changed for this review. It is one participant's development check with sampled visual review and confirmed intent, not a completely annotated independent benchmark.

## Accounting and settings

- Model: ResNet18 MPIIFaceGaze inference export, input `landmarks6-face-v1`.
- Eye policy: `trained-aperture-v1-experimental`; threshold 10 degrees; calibration 0-5 seconds.
- Total 87.979 s; 2,641 processed frames; 49 variable-duration intervals.
- Calibration 5.000 s; observation 82.979 s; available 77.679 s; unavailable 5.300 s.
- Post-calibration coverage **93.61%**. Total unavailable 10.300 s includes calibration.
- Unavailable reasons after calibration: eye opening 4.833 s, direction transition 0.467 s.
- Estimator throughput 30.045 FPS excludes capture, encoding and display.
- Interval durations reconcile without gaps, overlaps or nonpositive intervals.

## Reviewed portions

| Seconds | Reference | Output |
| --- | --- | --- |
| 8-15 | Confirmed phone-screen gaze, not lens fixation | Mixed center/down; angle unknown, not scored as camera-center error |
| 17-26 | Visibly up | Up 9.00 s |
| 27-33 | Center-like | Towards camera 6.00 s |
| 34-38 | Confirmed down gaze, not deliberate eye closure | Down 0.50 s; unavailable 3.50 s |
| 38-47 | Visibly down | Down 8.90 s; unavailable 0.10 s |
| 54-64 | Image-right | Right 10.00 s |
| 70-77 | Image-left | Left 7.00 s |
| 78-82 | Center-like | Towards camera 4.00 s |
| Around 82-88 | Four eye closure/reopening sequences | Four short down predictions around reopening, 0.80 s total |

Horizontal labels follow the unmirrored viewer image. Selected stable holds are not a substitute for an independently labelled full-video confusion matrix. Neither webcam angular accuracy nor a global correctness percentage is available.

## Corrections after participant clarification

The 8-15 s portion must not be labelled as lens-center ground truth. At 34-38 s the participant was attempting down gaze: 87.5% unavailable in that window is a **down-gaze coverage limitation**, not successful detection of deliberate eye closure. The apparent blink-recovery artifacts near the end remain a separate issue.

## Decision

Preserve this result and the prior original/experimental 47-second results. Freeze the MPII baseline and proceed to a separate RT-GENE experiment; the proposed second development recording was deferred by the developer. Reserve a new untouched recording for later model comparison. Keep down-gaze visibility, blink recovery and multi-person testing open.

[Machine-readable aggregate evidence](results/mpii_20261202/fresh_video_88sec_20261203.json). Source video, raw session export and participant images are not published.
