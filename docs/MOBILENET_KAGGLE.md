# MPIIFaceGaze MobileNetV3-Small: supervised baseline

Status: implementation and notebook preparation. Real dataset training runs on
Kaggle, not the laptop. No trained MobileNet accuracy, CPU FPS or improvement is
claimed before the result bundle is returned and evaluated.

## Fixed first experiment

The architecture is `mobilenetv3-small-v1`: torchvision MobileNetV3-Small,
explicit `IMAGENET1K_V1` initialization, final 1000-class linear layer replaced by
a 3-output linear layer, followed by unit-vector normalization. The existing
hidden classifier, Hardswish and dropout remain; all layers are trainable.

Use exactly the original 128x128 `landmarks6-face-v1` prepared crops, RGB conversion
and ImageNet mean/std. Do **not** switch to the pretrained classifier's default
224x224 evaluation transforms. Training and inference share the project transform.
The original ResNet18/GazeNet loaders and checkpoints remain supported.

Train p00-p10 (29,980), validate p11-p12 (3,665), test p13-p14 (2,841).
The original manifest fingerprint is checked before training/evaluation.
Initial settings match the archived ResNet18 run: 20 epochs maximum, batch 32,
AdamW lr=0.0001 and weight_decay=0.0001, patience 5, seed 42, two data workers and
two PyTorch threads. Loss remains cosine loss; there is no distillation, new
augmentation, scheduler, mixed precision or label/threshold tuning in this run.

This is one predeclared student experiment. Choose its best epoch by validation
mean angular error; compare with the archived ResNet18 validation result (6.209
degrees). Score the selected student once on the held-out test when ready and
retain weaker results too. The archived ResNet18 test mean is 7.404 degrees. This
is a single-seed project holdout, not official LOPO or proof of statistical superiority.
Kaggle runtime/library differences must be retained in the experiment record.

## Files on this laptop

```text
C:\workspace\eye-gaze-mpii-20261202\dist\mpii-mobilenet-code.zip
C:\workspace\eye-gaze-mpii-20261202\data\mpii-processed.zip
C:\workspace\eye-gaze-mpii-20261202\notebooks\MPIIFaceGaze_MobileNet_Kaggle.ipynb
```

Open these paths in File Explorer if chat download links fail. The existing MPII
processed input can be attached again; no new preprocessing is required. Use the
new code archive, not `gaze-training-code.zip` or the RT-GENE package. The new
packager uses an explicit file list so newly added, uncommitted code is included;
it never bundles source images, videos, weights or credentials.

## Kaggle sequence

1. Create a new private notebook and import `MPIIFaceGaze_MobileNet_Kaggle.ipynb`.
   Enable an available GPU and Internet. Attach the two ZIPs as private inputs.
   Expanded Kaggle ZIP inputs are also supported. Only one GPU is used even if two
   are exposed. Keep Kaggle's supplied torch/torchvision pair.
2. Run Setup. It validates the code package hashes, checks architecture support and
   CUDA, installs only the small preprocessing requirements, and saves environment
   details. ImageNet weights download when training begins; failed downloads stop
   training rather than silently using random initialization.
3. Run Prepare data. This copies/reuses already prepared images with progress and
   checks the full fingerprint, image/label validity and subject/image separation.
   Expected output is `READY: {'train': 29980, 'val': 3665, 'test': 2841}`.
4. Skip optional Restore on the first run. In Training set `RUN_TRAINING=True`,
   leave `RESUME=False`, then run it. A nonempty run is refused to prevent accidental
   overwrite. No real training has been performed locally to estimate accuracy.
5. On completion run Validation comparison/export. It verifies `best.pt` against
   validation history and creates a compact inference file, checking identical
   probe predictions. Comparison numbers are read from real artifacts only.
6. Inspect validation output. When the fixed experiment is ready for final scoring,
   set `RUN_FINAL_TEST=True` in Test. A matching existing test report is reused;
   it is not rescored or used to select training settings. Results include
   per-participant angular error and direction confusion/class support.
7. Run Download backup and download **mpii-mobilenet-results.zip**. It contains
   best/last training checkpoints, history/config, compact inference checkpoint
   and reports when available, data manifests, code hashes and environment.
   Merely leaving a ZIP in `/kaggle/working` does not preserve it after runtime loss.

After the result ZIP is downloaded, verify it locally, then benchmark the actual
trained student using the same CPU settings and development video as ResNet18.
Model-size savings alone do not establish preserved accuracy or faster app FPS.
The original ResNet18 artifact and baseline protocol must remain intact; create a
separate candidate CPU protocol with its verified checkpoint hash and architecture.
Do not use the older ResNet-specific `import_kaggle_results.py` for this new layout.

## Interruption and resume

Validation/export and frozen-test orchestration run in fresh Python processes,
as training does. This avoids reusing a stale notebook PyTorch module state.
If an older notebook reports `AttributeError: module 'torch' has no attribute
'_utils'` during export, rerun export in a fresh subprocess with an explicit
`import torch._utils`. Keep `weights_only=True`; this error alone does not establish
checkpoint corruption. Preserve the trained run and backup rather than retraining.

Stop the training cell and wait until it has exited before creating a backup. A
backup is attempted automatically when the training subprocess exits if a completed
checkpoint exists; the Download cell can also refresh it. Download and verify the
ZIP before shutting down. If interrupted before the first checkpoint, no completed
epoch is recoverable. An interrupted epoch restarts from the last completed epoch.

In a fresh runtime, attach the code, processed data and your downloaded results ZIP.
Run Setup and Prepare data. Set `RESUME_ARCHIVE` in Optional Restore to the exact
mounted results ZIP path (or its expanded folder containing `artifact_manifest.json`),
run Restore, then set `RESUME=True` and `RUN_TRAINING=True`.
Restore validates hashes and copies only allowlisted files; it refuses conflicting
working files. Preserve all settings and both checkpoints. Already completed or
early-stopped runs are retained instead of silently training for additional epochs.

To rebuild the notebook and code ZIP after source changes:

```powershell
cd 'C:\workspace\eye-gaze-mpii-20261202'
& 'C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation\.venv\Scripts\python.exe' scripts/package_mobilenet.py
```

Official architecture/weights reference:
[torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
