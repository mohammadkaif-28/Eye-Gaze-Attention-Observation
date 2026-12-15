# Knowledge distillation result and CPU comparison - 6 December 2026

**KD yields a small mean-error improvement over supervised MobileNet, but does not
preserve ResNet18 accuracy. ResNet18 remains the reference; no app default changed.**
The fixed alpha-0.25 run completed 17 epochs and selected epoch 12 by validation.
All epochs including 16 are present in the downloaded history. Validation mean
error: KD 8.335353, supervised 8.356548, ResNet18 6.208543 degrees.
Test mean reduction versus supervised: 0.119522 degrees (1.44%); gap to ResNet18:
0.794158 degrees. p13 improves while p14 and P90 slightly worsen. This single-seed
result does not establish consistent or statistically significant improvement.

## Measured comparison

Same AMD Ryzen 7 5825U Windows laptop, FP32 CPU batch 1, PyTorch threads 2,
interop threads 1, OpenCV threads 1, 30 warm-up forwards, three full passes.
All 2,841 p13/p14 test images and their content hashes match the archived baselines.

| Metric | ResNet18 | MobileNet | MobileNet + KD |
| --- | ---: | ---: | ---: |
| Test mean error (degrees) | 7.404 | 8.318 | 8.199 |
| Test median error (degrees) | 6.916 | 7.919 | 7.689 |
| Test P90 error (degrees) | 12.887 | 14.022 | 14.048 |
| Direction accuracy at 15 degrees (%) | 65.716 | 63.464 | 63.780 |
| p13 mean error (degrees) | 5.299 | 6.374 | 6.072 |
| p14 mean error (degrees) | 9.413 | 10.173 | 10.227 |
| Parameters | 11,178,051.000 | 1,520,931.000 | 1,520,931.000 |
| Inference checkpoint (MB) | 44.795 | 6.224 | 6.225 |
| Warmed forward mean (ms) | 24.769 | 8.243 | 10.269 |
| Warmed forward P95 (ms) | 32.027 | 10.359 | 15.437 |
| Headless video FPS | 17.107 | 33.477 | 28.649 |
| Dataset-process peak RSS (MiB) | 396.059 | 323.145 | 323.883 |
| Video-process peak RSS (MiB) | 496.875 | 422.309 | 423.359 |
| Post-calibration unavailable (%) | 6.387 | 6.789 | 6.789 |

These are separately recorded runs, not interleaved controlled timing. Power,
temperature and background load are uncontrolled; small speed differences between
the identical MobileNet architectures should not be credited to distillation.
Raw reports retain source hashes. The training code gained KD support; dataset
forward inference and video processing rules remain the same. No GPU training ran locally.

The complete saved-video loop includes decode, resize, face detection, gaze inference,
calibration and timeline processing; it excludes GUI, live capture and recording.
It is not Raspberry Pi performance. Process lifetime peak RSS includes Python,
libraries, loading and benchmark overhead; it is not model-only or GUI RAM.

## Interpretation and verification

The same 87.98-second development video was replayed three times, 2,641 frames each.
Settings: 10-degree video threshold, 0-5 second recorded calibration, experimental
trained-aperture visibility policy. This video lacks complete direction ground truth:
unavailable rate measures coverage, not correctness. Dataset direction scoring uses
a separate frozen 15-degree threshold, with zero up examples and only five right.
The dataset protocol is the project holdout, not official MPIIFaceGaze LOPO.

Archive CRC and all 15 manifest hashes passed. Dataset manifests match local data,
teacher hash/loss metadata match the fixed experiment, best epoch/export probe pass,
and local CPU confusion equals Kaggle exactly (mean error within 0.001 degree).
The earlier packaged smoke-check also completed successfully before disconnection;
its saved verification record was recovered. The existing full suite passed 67 tests
on 5 December; this import/benchmark changed no model or pipeline implementation.

## Artifacts and next work

- [Three-model CSV](results/distillation_20261206/three_model_comparison.csv)
- [Comparison and verification JSON](results/distillation_20261206/three_model_comparison.json)
- [CPU dataset report](results/distillation_20261206/cpu_dataset.json)
- [CPU video report](results/distillation_20261206/cpu_video.json)
- [Kaggle test report](results/distillation_20261206/test_metrics.json)
- [Import verification](results/distillation_20261206/import_verification.json)

Local inference checkpoint: `models/mpii_mobilenet_kd.pt` (ignored by Git).
Reproduce with `scripts/benchmark_cpu.py dataset` or `video`, adding
`--protocol configs/cpu_distillation_v1.json --checkpoint models/mpii_mobilenet_kd.pt`
and a new `--output` path. Video/face-model paths are in the baseline protocol.

Preserve all three candidates. Next planned optimization is ONNX FP32 parity and
CPU benchmarking before any INT8 trial; assess quantization drift with validation
data and keep test reports descriptive. Do not tune the current KD run on test results.
FGI-Net investigation, RT-GENE preparation, RT-BENE eye-state work and actual Pi
measurements remain separate pending tasks. No ONNX/INT8 result is claimed here.
