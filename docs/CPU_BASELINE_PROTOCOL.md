# CPU baseline protocol

This is step 1 of the lightweight-model experiment. Preserve the existing ResNet18
weights and measure them before training MobileNetV3-Small, investigating FGI-Net,
distillation, ONNX or INT8. Training remains on Kaggle. No model, crop, direction
threshold or application default is changed by the benchmark.

## Reproducible inputs

`configs/cpu_baseline_v1.json` pins the inference checkpoint SHA256, original MPII
manifest fingerprint, participants, image count, face asset and development-video
hash. A mismatched asset fails before it can be reported as the same baseline.
Reports cannot overwrite an existing output. Images, videos and weights remain
private and outside Git.

- MPIIFaceGaze: p00-p10 train, p11-p12 validation, p13-p14 test; 2,841 test crops.
- Shared `landmarks6-face-v1`, 128 x 128, unchanged RGB/ImageNet normalization.
- CPU FP32, batch 1, two PyTorch intra-op threads, one inter-op thread.
- Dataset mode: 30 warm-up forwards, then three complete test-manifest passes.
  Mean/median/P90 angular error and direction confusion use the first pass only.
  Later passes measure timing; they do not select a model or tune thresholds.
- Model latency excludes JPEG reading, transforms, face detection and drawing.
  Images are loaded one at a time. All test-image bytes are hashed before timing;
  disk-cache conditions are not a cold-storage benchmark.
- Video mode: three complete sequential replays of the existing 87.98-second
  development recording. A new estimator is created each time; closed estimators
  and timing wrappers are released before the next replay.
- Video settings remain experimental aperture policy, 10-degree direction
  threshold, and explicitly excluded lens-calibration interval 0-5 seconds.
  The dataset direction rule remains 15 degrees; these are distinct protocols.
- OpenCV uses one thread in this timing harness. MediaPipe's internal threadpool
  is not controlled by `torch.set_num_threads`. Versions are recorded.

## What the numbers mean

| Measurement | Includes | Excludes / limitation |
| --- | --- | --- |
| Model forward latency | Warmed ResNet18 CPU forward, batch 1 | I/O, transforms, detector and UI |
| Headless video processing FPS | Decode, BGR conversion, resize, estimator, calibration, timeline and small timing overhead | Live capture, Qt rendering, recording, export and initialization |
| FPS including initialization | Same video loop plus estimator/model creation | Python imports, display and capture |
| Estimator stage | Landmarker, quality checks, head pose, accepted-frame gaze prediction, annotation drawing | Decode, resize, GUI and timeline |
| Landmarker stage | `detect_for_video` | Other estimator work |
| Gaze pipeline stage | Face crop, transform, model forward and angle conversion when gates accept | Rejected frames |
| Peak process RSS | OS high-water mark over a fresh CLI process, including imports, loading and benchmark overhead | Not model-only RAM and not full GUI RAM |
| Post-calibration unavailable rate | Duration without an accepted timeline direction after 5 seconds | Not gaze accuracy or a blink score |

The stage timings are nested: estimator contains landmarker and gaze pipeline;
gaze pipeline contains forward. Do not add all these columns together. A frame
rejected before prediction does not pay the gaze-forward cost, so the report also
records the fraction of frames reaching that model. Overall FPS is total frames
divided by total wall time, not an average of per-frame reciprocal latencies.

This recording already informed development review. It is a performance workload,
not a fresh accuracy test. Its complete frame-level gaze labels and target vectors
are unavailable. Dataset angular error is the accuracy reference for this step.

## Commands

From the maintained checkout, use the existing project virtual environment. Run
these commands sequentially so timing workloads do not compete with each other.
The sample command reuses the local files already supplied by the developer.

```powershell
cd 'C:\workspace\eye-gaze-mpii-20261202'
$python = 'C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation\.venv\Scripts\python.exe'

& $python scripts/benchmark_cpu.py dataset --output runs/cpu_baseline_repeat/dataset.json

& $python scripts/benchmark_cpu.py video --video 'C:\Users\mdkai\Downloads\obser1min_28sec.mp4' --face-model 'C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation\models\face_landmarker.task' --output runs/cpu_baseline_repeat/video.json
```

For another machine, provide its local `--checkpoint`, `--data`, `--video` and
`--face-model` paths. Preserve the protocol and verified inputs. Use a new output
path for each independent repeat. No camera is opened and no packages, images or
models are downloaded by these commands.

On Windows, peak RSS comes from `GetProcessMemoryInfo / PeakWorkingSetSize`.
On Linux, including a future Raspberry Pi run, it uses `getrusage().ru_maxrss`.
Comparisons across OSes/frameworks must account for runtime differences.

## Comparison rules and next step

1. Retain this ResNet18 reference and the original Kaggle accuracy report.
2. Train the first MobileNetV3-Small candidate on the same MPII subject split and
   input contract; select settings using validation. Distillation is a separate
   experiment after the supervised student baseline.
3. Future candidate protocols must explicitly change the architecture/checkpoint
   fields while retaining data, preprocessing and timing controls. Never relabel
   a different checkpoint as the ResNet18 baseline.
4. Compare overall and per-subject angular error, latency, peak RSS and video
   availability together. Agree accuracy tolerance and target FPS before choosing
   a candidate. A smaller file alone is not evidence of a successful replacement.
5. Actual Raspberry Pi model/RAM/OS, on-device timing, GUI/live overhead and sustained
   thermal behavior remain pending. Laptop numbers cannot establish Pi performance.
6. RT-GENE data preparation and RT-BENE eye-state evaluation remain separate work.

Method references: [PyTorch timing and warm-up](https://docs.pytorch.org/docs/stable/benchmark_utils.html),
[Windows process memory measurements](https://learn.microsoft.com/en-us/windows/win32/psapi/process-memory-usage-information).
