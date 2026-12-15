# ResNet18 CPU baseline - 5 December 2026

The existing MPIIFaceGaze model reproduces its archived held-out result on laptop
CPU: **7.404478 degrees mean angular error**, versus 7.404482 degrees in the Kaggle
report. The 0.000004-degree difference is numerical, not an accuracy improvement.
The direction confusion matrix is unchanged. No model was trained or tuned.

## Model and dataset measurement

| Measurement | Result |
| --- | ---: |
| Test participants / samples | p13-p14 / 2,841 |
| Mean / median / P90 angular error | 7.404 / 6.916 / 12.887 degrees |
| p13 / p14 mean angular error | 5.299 / 9.413 degrees |
| Parameters | 11,178,051 |
| Inference checkpoint file | 44,794,827 bytes (44.79 MB; 42.72 MiB) |
| Warmed forward mean / median | 24.77 / 24.46 ms |
| Warmed forward P90 / P95 | 29.61 / 32.03 ms |
| Model-only serial throughput | 40.37 forwards/s |
| Dataset-benchmark process peak RSS | 396.06 MiB |
| Timed forwards | 8,523 across three full test passes |

The individual pass means were **24.73, 24.11 and 25.47 ms**. The peak RSS includes
Python, PyTorch, torchvision, checkpoint loading, metadata and the measurement
harness. It is not the 42.72 MiB checkpoint size or the full desktop app's memory.
Model throughput excludes image reading, transforms, face detection and GUI work.

The existing test remains direction-imbalanced: no up and only five right examples
under the 15-degree rule. The p13/p14 error difference is a reason to retain
per-participant metrics in future model comparisons; the overall mean alone can
hide a regression for one participant. This is the project's holdout protocol,
not official MPIIFaceGaze leave-one-person-out evaluation.

## Recorded-video measurement

Three complete sequential replays of the previously supplied 87.98-second
development clip finished, with **2,641 frames each (7,923 total)**. This is a
headless processing benchmark, not live GUI FPS or a new labelled accuracy test.

| Measurement | Result |
| --- | ---: |
| Aggregate headless video processing FPS | **17.11** |
| Pass 1 / 2 / 3 processing FPS | 16.36 / 17.59 / 17.43 |
| Processing wall time per 87.98-second clip | 161.46 / 150.17 / 151.52 seconds |
| Estimator mean time per source frame | 51.97 ms |
| Face-landmarker mean time per source frame | 18.75 ms |
| Gaze forward mean time per executed call in the video pipeline | 30.25 ms |
| Frames reaching the gaze model | 2,496 / 2,641 (94.51%), every pass |
| Video-benchmark process peak RSS | **496.88 MiB** |
| Post-calibration available / observation time | 77.68 / 82.98 seconds |
| Post-calibration unavailable time rate | **6.39%**, every pass |

Coverage reproduces the earlier **93.61%**, not accuracy. Initialization took 7.53,
0.30 and 0.34 seconds; it is excluded from the headline loop FPS and separately
included in each JSON pass's startup-inclusive rate. First-pass decode took longer
than later passes. Both cold/warm effects and background load remain uncontrolled.

The following breakdown uses disjoint timing components as fractions of the total
463.15-second processing wall time across all three passes:

| Component | Share of processing wall time |
| --- | ---: |
| Gaze model forward | **48.91%** |
| Face landmarks | **32.08%** |
| Decode and BGR conversion | 9.40% |
| Resize | 1.64% |
| Other processing: quality checks, crop/normalization, angles, timeline and loop overhead | 7.97% |

A lighter gaze network can address a substantial cost, but face landmarks and
other work also contribute. Speed improvement for the complete application must
be measured, not inferred from checkpoint size or forward-only throughput. The
30.25 ms forward time inside the video pipeline differs from the isolated 24.77 ms
dataset measurement because the workload and surrounding CPU activity differ.

These measurements do not establish 30 FPS live performance. They also cannot be
used as a regression comparison against the earlier 30.05 estimator-only FPS:
timing scope, threading controls and machine conditions differ. MediaPipe emitted
unsuccessful telemetry-connection logs; all local processing passes still completed.

## Hardware and controls

- AMD Ryzen 7 5825U; Windows 11 x64; 16 logical CPUs reported by the OS.
- Existing Python 3.12.10 environment, PyTorch 2.15.0, torchvision 0.29.2.
- CPU FP32, batch 1, two intra-op threads, one inter-op thread; OpenCV one thread
  in video mode. The MediaPipe threadpool is separate.
- Fixed checkpoint, manifests, crop profile, preprocessing and video settings;
  exact hashes and software versions are included in the JSON evidence.
- Thirty warm-up model forwards before the timed dataset passes. Video replay
  starts with a fresh detector and includes startup frames; initialization time is
  reported separately. Dataset and video run in separate processes, sequentially.
- Power mode, temperature and other laptop applications are not controlled.
  These are preliminary host measurements, not a Raspberry Pi performance claim.

## What is complete and what remains

The CPU benchmark harness, held-out accuracy reproduction, three-pass video timing
and aggregate baseline report are complete. **All 60 automated tests passed**, with
four new checks for timing aggregation, calibration-excluded unavailable accounting,
input-hash protection and native process-memory measurement.
Weights, application defaults and visibility/calibration logic are unchanged.
MobileNetV3-Small training, FGI-Net review, knowledge distillation, ONNX, INT8 and
RT-BENE eye-state experiments have not started in this step. RT-GENE preparation
continues as a separate dataset task; no RT-GENE model result is claimed.

Actual Raspberry Pi model/RAM/OS and on-device measurements remain pending, as do
full live GUI FPS/RAM, long-session thermal testing and independent webcam accuracy.
The next model experiment is supervised MobileNetV3-Small on the same MPII split,
followed by a distinct teacher/student distillation comparison. Accuracy tolerance
and required deployment FPS must be agreed before selecting a replacement.

## Evidence and reproduction

- [Frozen protocol](../configs/cpu_baseline_v1.json)
- [Dataset measurements](results/cpu_baseline_20261205/dataset.json)
- [Video measurements and stage timings](results/cpu_baseline_20261205/video.json)
- [Baseline comparison row (CSV)](results/cpu_baseline_20261205/baseline_summary.csv)
- [Verification record](results/cpu_baseline_20261205/verification.json)
- [Benchmark commands and metric definitions](CPU_BASELINE_PROTOCOL.md)
- [Benchmark script](../scripts/benchmark_cpu.py)
- [Original Kaggle test result](results/mpii_20261202/test_metrics.json)

Source videos, crops and checkpoints stay local/private. Reports contain aggregate
measurements and hashes, not participant images or frame-level observations.
Each run records its source hashes. Between the dataset run and video run, the
benchmark's video branch received resource-cleanup/progress-print changes; the
dataset benchmark and application/model source were unchanged.
