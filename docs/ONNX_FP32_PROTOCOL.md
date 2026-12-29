# ONNX FP32 conversion protocol

This experiment converts the three frozen MPIIFaceGaze checkpoints without training,
retuning directions or changing the application. ResNet18 remains the reference.
Raspberry Pi model/RAM/OS and hardware availability are pending.

## Frozen comparison

- Same project holdout: train p00-p10, validation p11-p12, test p13-p14 (2,841 images).
- Same `landmarks6-face-v1` 128x128 RGB crop and existing `TRANSFORM` ImageNet normalization.
- ONNX takes an **already normalized FP32 tensor [1,3,128,128]** and returns a
  **unit gaze vector [1,3] in gaze360 coordinates**. Detection, cropping, normalization,
  temporal filtering, calibration and direction classification are outside the graph.
- Dynamo exporter, opset 18, static batch 1, embedded weights, ONNX checker and export probe.
- ONNX Runtime CPUExecutionProvider only, graph optimizations enabled, sequential
  execution, two intra-op threads. PyTorch uses two intra-op and one inter-op thread.
- The new config freezes gates before held-out conversion evaluation: component
  `atol=1e-5, rtol=1e-4`, maximum vector angle 0.01 degrees, mean angular error
  difference <=0.001 degrees, zero direction disagreements at the unchanged 15-degree
  threshold, finite unit vectors. These are numerical parity gates, not a deployment
  accuracy-loss budget. Failure blocks benchmarking; do not relax gates to fit test results.
- Paired angular errors use normalized float64 atan2 of cross-product norm and dot
  product, avoiding unstable near-zero FP32 acos. The original PyTorch FP32 acos metric
  is also checked against the archived baseline within 0.001 degrees.
- Full test-image bytes, tensor-cache bytes, model and checkpoint hashes are recorded.
  Export probe is only a smoke check; all 2,841 images must pass the complete evaluation.

## Environment

Use a separate environment with the existing CPU PyTorch/torchvision stack and
`requirements-onnx.txt`. Do not replace the desktop application's environment.
The local `.venv-onnx` uses the existing desktop stack through a `.pth` file; ONNX
dependencies live locally in the experiment environment. This reuses large installed
CPU packages without modifying them; it is not a portable standalone environment.
Exact package versions are stored in each parity report. ONNX model files, tensor
caches and virtual environments are ignored by Git.

Official references:
- [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx_export.html)
- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
- [ONNX Runtime CPU threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## Run one model (PowerShell)

```powershell
cd 'C:\workspace\eye-gaze-mpii-20261202'
$onnxPython = '.\.venv-onnx\Scripts\python.exe'

& $onnxPython scripts/onnx_experiment.py prepare --checkpoint models/mpii_resnet18.pt --baseline-protocol configs/cpu_baseline_v1.json --output runs/onnx_fp32_repeat/resnet18

& $onnxPython scripts/onnx_experiment.py benchmark --runtime torch --checkpoint models/mpii_resnet18.pt --bundle runs/onnx_fp32_repeat/resnet18 --output runs/onnx_fp32_repeat/resnet18/torch_cpu.json

& $onnxPython scripts/onnx_experiment.py benchmark --runtime onnx --bundle runs/onnx_fp32_repeat/resnet18 --output runs/onnx_fp32_repeat/resnet18/onnx_cpu.json
```

For supervised MobileNet use `models/mpii_mobilenet.pt` and
`configs/cpu_mobilenet_v1.json`. For KD use `models/mpii_mobilenet_kd.pt` and
`configs/cpu_distillation_v1.json`. Use distinct output folders.
Existing outputs are never overwritten. Failed preparation retains diagnostics;
use a new folder after fixing the cause. Preparation stores approximately 533 MiB
of normalized private inputs per model so both benchmark processes receive identical
bytes without importing PyTorch into the ONNX process.

## Measurement limits

Run benchmarks sequentially, in separate fresh processes. Thirty warm-up forwards,
three passes over every test tensor, batch 1. Conversion and disk reading are outside
the forward timer. Do not run training or other compute-heavy jobs concurrently.
Report mean/P95 latency, individual passes, artifact bytes and process-lifetime peak
RSS. RSS includes Python, package imports, initialization and tensor reading; it is
not model-only RAM. CPU seconds and loop wall time are diagnostic counters, not a
sampled system CPU-utilization measurement. Power/temperature/background tasks remain
uncontrolled. Sequential runtime ordering can affect timing, so gains are preliminary.

Forward calls/second are **not application FPS**. This step does not benchmark
MediaPipe, recording, display, video decoding or the full application. Earlier video
benchmarks are PyTorch measurements and must not be relabelled as ONNX results.
No Pi, INT8, new unseen-person accuracy or RT-BENE result is claimed.

Next: confirm target hardware, then define a separate INT8 protocol using training
samples for quantization calibration and validation for configuration selection.
Keep test participants out of calibration. Compare FP32 and INT8 accuracy and actual
target performance before selecting a deployment model.
