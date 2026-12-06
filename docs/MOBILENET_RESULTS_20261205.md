# MobileNetV3-Small supervised result and CPU comparison

The Kaggle run completed 17 epochs and selected epoch 12 using validation only.
Validation mean error is 8.356548 degrees versus ResNet18's 6.208543 degrees.
Held-out mean error increased by 0.914 degrees.
**Keep ResNet18 as the reference model. Accuracy preservation has not been achieved.**
This is a single-seed comparison, not a statistical significance claim.

## Same laptop measurements

AMD Ryzen 7 5825U, Windows, CPU FP32, batch 1; two intra-op threads, one inter-op
thread and one OpenCV thread. Same 128x128 crop profile and test-image content.
Each model's recorded benchmark has 30 warm-up forwards and three full timing passes.
MobileNet was measured after the archived ResNet18 baseline, not interleaved with it.

| Metric | ResNet18 | MobileNetV3-Small |
| --- | ---: | ---: |
| Mean angular error (degrees) | 7.404 | 8.318 |
| Median angular error (degrees) | 6.916 | 7.919 |
| P90 angular error (degrees) | 12.887 | 14.022 |
| Direction accuracy at 15 degrees (%) | 65.716 | 63.464 |
| Parameters | 11,178,051.000 | 1,520,931.000 |
| Checkpoint bytes | 44,794,827.000 | 6,223,857.000 |
| Warmed forward mean (ms) | 24.769 | 8.243 |
| Warmed forward P95 (ms) | 32.027 | 10.359 |
| Model-only forwards/s | 40.374 | 121.316 |
| Headless recorded-video FPS | 17.107 | 33.477 |
| Dataset-process peak RSS (MiB) | 396.059 | 323.145 |
| Video-process peak RSS (MiB) | 496.875 | 422.309 |

Measured forward speed ratio: 3.00x;
headless video speed ratio: 1.96x.
Inference file size reduction: 86.11%.
RSS is process lifetime peak including imports, loading and benchmark overhead,
not model-only RAM or full GUI RAM. Machine load, temperature and power are uncontrolled.
These figures do not establish Raspberry Pi or live-camera GUI performance.
Raw reports retain source hashes. Since the original dataset baseline, the code
gained MobileNet architecture support and benchmark video cleanup/progress logging;
the archived baseline is preserved rather than relabelled as a simultaneous run.

## Accuracy and coverage

The test contains 2,841 images from p13/p14. CPU and Kaggle confusion matrices
match exactly; mean angular error agrees within 0.001 degree. Per-subject CPU errors:

| Subject | ResNet18 error | MobileNet error |
| --- | ---: | ---: |
| p13 | 5.299 | 6.374 |
| p14 | 9.413 | 10.173 |

At the fixed 15-degree dataset threshold, correct left predictions improved from
166 to 272, while correct towards-camera predictions fell from 970 to 803.
The test includes zero up and five right examples: aggregate direction accuracy
cannot establish balanced five-direction performance. This is the project holdout,
not official MPIIFaceGaze LOPO.

The same 87.98-second development video was processed three times (2,641 frames
per pass). Settings remained 10-degree direction threshold, 0-5 second recorded
center calibration and experimental trained-aperture visibility policy.
Post-calibration unavailable rate: ResNet18 6.39%,
MobileNet 6.79%. Coverage is not direction correctness.
Gaze-call counts and per-stage times remain in each raw report; rejected frames
can skip the gaze forward, so end-to-end throughput must be read with coverage.

## Artifacts and next step

The downloaded results ZIP passed CRC and all 15 manifest SHA256 checks. Its
data manifests exactly match the local frozen MPII data. The safe checkpoint load,
validation-best epoch and export probe were verified locally. The imported
checkpoint is `models/mpii_mobilenet.pt`; existing ResNet18 defaults are preserved.

- [Comparison CSV](results/mobilenet_20261205/cpu_comparison.csv)
- [Comparison and verification JSON](results/mobilenet_20261205/cpu_comparison.json)
- [Raw CPU dataset report](results/mobilenet_20261205/cpu_dataset.json)
- [Raw CPU video report](results/mobilenet_20261205/cpu_video.json)
- [Kaggle test metrics](results/mobilenet_20261205/test_metrics.json)
- [Import verification](results/mobilenet_20261205/import_verification.json)

Next: a separately named ResNet18-to-MobileNet distillation experiment using train
subjects only for optimization and validation subjects for selection. Do not tune
against this test result. Preserve this supervised candidate as the student baseline.
FGI-Net review, ONNX/INT8, RT-BENE eye-state evaluation and on-device Raspberry Pi
measurements remain pending. RT-GENE preparation remains separate.

Reproduce with `scripts/benchmark_cpu.py`, `--protocol configs/cpu_mobilenet_v1.json`
and `--checkpoint models/mpii_mobilenet.pt`; run dataset/video modes in separate
processes with new output paths. Use the same video and face-model paths as the
[baseline protocol](CPU_BASELINE_PROTOCOL.md). Real training was not repeated locally.
