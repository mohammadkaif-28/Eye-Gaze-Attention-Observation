# MPIIFaceGaze knowledge distillation: first fixed experiment

Status (6 December 2026): the first fixed Kaggle run and test are complete:
KD mean test error 8.199 degrees, versus supervised MobileNet 8.318 and ResNet18
7.404. Preserve all three results. The instructions below reproduce the experiment;
they are not a request to retrain it. See the [measured comparison](DISTILLATION_RESULTS_20261206.md).

## Design

- Teacher: frozen `resnet18-v1`, verified compact checkpoint SHA256
  `97bd6ae6c1d66521a140f4798f56379bdd1fa5c93a3d2b3ced8c6087fa52dd19`.
- Student: **fresh ImageNet-initialized MobileNetV3-Small**, not fine-tuning the
  previously trained supervised checkpoint. Same regression head and 1,520,931 parameters.
- Inputs: the existing 128x128 `landmarks6-face-v1` crops and shared RGB/ImageNet
  normalization. The teacher and student see exactly the same train batch.
- Loss: `0.75 * mean(1 - dot(student, label)) + 0.25 * mean(1 - dot(student, teacher))`.
  Outputs are unit gaze vectors. This is output-vector regression distillation;
  class-logit temperature and KL are not used. Alpha 0.25 is a fixed first experiment,
  not an established optimum. Teacher errors can also be transferred.
- Teacher uses eval mode, frozen parameters and no gradients; it is excluded from
  the optimizer. No teacher forward on validation or test images during training.
- Same train p00-p10 / val p11-p12 / test p13-p14, fingerprint
  `82357f29294cead5b56282acd4073e338aedad79ecddf0c3f99121eaf153db90`.
- Same supervised optimization: AdamW lr 1e-4, weight decay 1e-4, batch 32,
  gradient clip 1.0, seed 42, all student layers trainable, max 20 epochs,
  validation-mean-error early stopping with patience 5. No AMP/scheduler/augmentation.
- Validation picks the checkpoint. Test reports are descriptive and never used
  for tuning alpha/epochs/thresholds. This already-used test is not a new untouched
  final deployment set; future deployment acceptance needs independent recordings.
- Compare with both archived baselines. Single seed and different training runtimes
  limit causal attribution; do not promise statistical significance or better accuracy.

PyTorch's [official distillation tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
documents frozen teacher/eval/no-grad mechanics. The unit-vector cosine mixture here
is this project's regression experiment, not that tutorial's classification recipe.

## Upload and run in order

Use a **new private notebook** so the existing supervised results are preserved.

1. Upload `notebooks/MPIIFaceGaze_Distillation_Kaggle.ipynb` as the notebook.
2. Attach these two files as private inputs:
   - `dist/mpii-distillation-code.zip` — includes code **and the frozen teacher**.
     Keep this bundle private; weights are not committed to Git.
   - `data/mpii-processed.zip` — the existing prepared data; do not preprocess again.
3. Enable a Kaggle GPU and Internet for initial ImageNet weight/dependency downloads.
   The notebook preserves Kaggle's torch/torchvision pair and uses one GPU.
4. Run **Setup**, then **Reuse crops and verify teacher**. Expected counts:
   train 29,980, validation 3,665, test 2,841. The second step also verifies teacher
   hash and input/dataset contract. Runtime files may disappear even if old logs remain.
5. First run: skip Optional Restore. In Train set `RUN_TRAINING=True`, `RESUME=False`.
   Do not change the fixed config for this run. Teacher inference adds training cost;
   no measured duration estimate is available yet.
6. Run **Validation comparison and inference export**. Share the output before
   proceeding to the fixed test. Do not substitute the last epoch for best.pt.
7. After validation review, set `RUN_FINAL_TEST=True` in Optional Fixed Test and run once.
8. Run Refresh and Download; save `mpii-distillation-results.zip` locally before
   ending the runtime. The archive contains best/last checkpoints, compact student,
   training history, reports, metadata and hashes. It excludes images and teacher weights.

All ML steps use fresh subprocesses, including export and resume, to avoid stale
notebook imports. Checkpoints retain `weights_only=True` loading. Inference export
contains only the student weights plus teacher-hash metadata: the teacher is not
needed during deployment. No app defaults change during this experiment.

## Runtime reset or interruption

Stop the training cell and wait for the process to exit. A backup is attempted
after each training invocation exits if a completed checkpoint exists. Refresh and
download the ZIP while the runtime files still exist. An unfinished epoch is rerun.

In a new runtime attach the same code/teacher input, prepared data and downloaded
**KD** results ZIP. Run Setup and Prepare, set `RESUME_ARCHIVE` to the input ZIP or
expanded folder containing its artifact_manifest.json, then run Restore. Set
`RUN_TRAINING=True` and `RESUME=True`. Completed or early-stopped runs are retained.
Changed teacher/loss/settings, mismatched history and conflicting files are rejected.
A supervised MobileNet results ZIP is not a KD resume checkpoint.

If the kernel fails abruptly, backup code may not execute. Downloading a completed
ZIP is necessary for persistence; notebook logs/Quick Save alone are insufficient.

## Local commands

Build only (does not train):

```powershell
cd 'C:\workspace\eye-gaze-mpii-20261202'
& 'C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation\.venv\Scripts\python.exe' -m scripts.package_distillation
```

Kaggle fresh-process actions are implemented by `scripts/distillation_experiment.py`:
`prepare`, `restore --archive PATH`, `train [--resume]`, `export`, `test`, `backup`.
New paths: `/kaggle/working/eye-gaze-distillation`, `mpii_kd_run`, `mpii_kd_results`.
The prepared crops still use `/kaggle/working/mpii_full`.

After training: verify/download results, then evaluate accuracy and repeat the same
CPU protocol. Architecture size is unchanged, but do not copy previous measured
FPS as if it were a new KD benchmark. ONNX/INT8 and Raspberry Pi deployment remain later steps.
