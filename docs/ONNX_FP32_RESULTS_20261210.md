# ONNX FP32 results — 10 December 2026

All three frozen gaze models passed conversion verification on all 2,841 MPIIFaceGaze
test images (p13 and p14). ONNX Runtime reduced measured CPU forward time on this
laptop while preserving predictions within the frozen numerical tolerances.
**ResNet18 remains the accuracy reference. No application backend was replaced.**

## Accuracy preservation

| Model | PyTorch mean error (deg) | ONNX mean error (deg) | Maximum prediction-vector angle difference (deg) | Direction disagreements / 2,841 |
| --- | ---: | ---: | ---: | ---: |
| ResNet18 | 7.404476883 | 7.404477601 | 0.000047270 | 0 |
| MobileNetV3-Small | 8.318161132 | 8.318160853 | 0.000169907 | 0 |
| MobileNet + KD | 8.198637541 | 8.198637745 | 0.000138814 | 0 |

All component, unit-vector, maximum-angle, mean-error-delta and direction-agreement
gates passed. Maximum absolute component differences were 7.30e-7, 2.86e-6 and
2.15e-6 respectively. Full numerical settings were fixed in
[`onnx_fp32_v1.json`](../configs/onnx_fp32_v1.json) before evaluation.

Paired metrics use float64 normalized atan2 angles for numerical stability. The
archived FP32 acos calculation was also reproduced within 0.001 degrees for every
model. Tiny last-decimal differences from earlier reports are numerical, not a new
training result. Zero disagreement means ONNX preserved each model's classifications;
it does **not** mean those classifications are always correct.

The dataset fingerprint is unchanged:
`82357f29294cead5b56282acd4073e338aedad79ecddf0c3f99121eaf153db90`.
All test-image contents also match the archived CPU baseline:
`213490b729eabbf1ce60af2a6283055459b422dee14d0a13d2beadcfe16b70c4`.
All three models used identical normalized tensor-cache bytes. There was no new
training, subject split, threshold tuning, calibration or model selection.

## Fresh laptop CPU comparison

AMD Ryzen 7 5825U / Windows 11, Python 3.12.10, CPU FP32, batch 1, two intra-op
threads. Thirty warm-up calls, three passes of 2,841 inputs per runtime. Each
model/runtime ran sequentially in a separate fresh process. The ONNX benchmark
process explicitly checks that PyTorch is not imported.

| Model | PyTorch forward mean / P95 (ms) | ONNX forward mean / P95 (ms) | Measured forward speedup | PyTorch / ONNX peak process RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| ResNet18 | 22.783 / 28.494 | 12.654 / 16.720 | 1.80x | 384.97 / 174.43 |
| MobileNetV3-Small | 7.594 / 10.675 | 1.040 / 1.430 | 7.30x | 306.34 / 72.27 |
| MobileNet + KD | 7.252 / 9.094 | 1.009 / 1.366 | 7.18x | 307.27 / 72.55 |

These compare freshly measured runtimes, not new ONNX results against older
PyTorch timings. Power, thermal state and background load were uncontrolled and
runtime order was sequential; speedup ratios are preliminary laptop observations.
Do not interpret the small supervised-versus-KD timing difference as a KD benefit:
their architecture is the same. RSS is an OS process-lifetime high-water mark,
including imports, initialization and runtime overhead, not model-only or full-app RAM.

**Forward timing is not end-to-end FPS.** Camera capture, face detection, cropping,
normalization, decoding, calibration, temporal filtering and GUI rendering are outside
this timer. Existing video-FPS reports remain PyTorch-only. No ONNX full-pipeline,
Raspberry Pi or CPU-utilization sampling results are claimed here.

## Artifact size and environment

| Model | Original checkpoint (MB, decimal) | ONNX FP32 (MB, decimal) |
| --- | ---: | ---: |
| ResNet18 | 44.795 | 44.806 |
| MobileNetV3-Small | 6.224 | 6.423 |
| MobileNet + KD | 6.225 | 6.423 |

FP32 export did not compress the weights. Smaller memory/timing measurements do not
imply smaller model files. INT8 has not been performed.

- PyTorch 2.15.0+cpu / torchvision 0.29.2+cpu; ONNX 1.23.2;
  ONNX Script 0.7.2; ONNX Runtime 1.32.0; NumPy 2.5.5.
- Dynamo exporter, opset 18, static input `[1,3,128,128]`, output `[1,3]`, weights
  embedded. RGB/ImageNet normalization and `landmarks6-face-v1` preprocessing are
  external to the graph and unchanged.
- ONNX checker, exporter smoke verification and full real-image parity passed.
- **71 automated tests passed**, including sign-error rejection, near-boundary
  direction disagreement, nonfinite/zero vectors and preserving existing evidence.
- The Windows exporter Unicode-console issue was fixed with UTF-8 output, without
  changing model weights or exporter semantics.

## Evidence and reproduction

- [Comparison CSV](results/onnx_fp32_20261210/comparison.csv)
- [Comparison JSON](results/onnx_fp32_20261210/comparison.json)
- [Protocol and commands](ONNX_FP32_PROTOCOL.md)
- [ResNet18 parity](results/onnx_fp32_20261210/resnet18/parity.json)
- [MobileNet parity](results/onnx_fp32_20261210/mobilenet/parity.json)
- [KD parity](results/onnx_fp32_20261210/mobilenet_kd/parity.json)

Each model's results folder includes the corresponding fresh `torch_cpu.json` and
`onnx_cpu.json` with individual passes, hashes, environment and memory measurements.
Private models and tensors remain outside Git under:

```text
runs/onnx_fp32_20261210/resnet18_v2/model.onnx
runs/onnx_fp32_20261210/mobilenet/model.onnx
runs/onnx_fp32_20261210/mobilenet_kd/model.onnx
```

## Decision and next work

ONNX FP32 is a successful numerical conversion candidate for all three models on
this test set. ResNet18's accuracy advantage remains, and the existing application
continues using its current backend. Integration and full-pipeline ONNX measurements
are still pending.

Next define a separate INT8 experiment with training-only calibration and validation
for configuration decisions. Record target Pi model/RAM/OS before choosing its
deployment configuration, then measure actual hardware CPU usage, memory, latency,
full-pipeline FPS and thermal behavior. FGI-Net investigation, more unseen participants,
RT-GENE gaze training and separate RT-BENE eye-state evaluation remain open. This
two-person project holdout is not official MPIIFaceGaze LOPO or deployment acceptance.
