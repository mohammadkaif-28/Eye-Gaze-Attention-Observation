# MPIIFaceGaze: preparation, Kaggle comparison and webcam validation

## Dataset experiment status (2 December 2026)

For the subsequent video fixes, fresh recording review and decision to freeze the baseline, see the [3 December milestone](MPII_MILESTONE_20261203.md).

Implementation, preparation, Kaggle GPU comparison and held-out dataset evaluation
are complete. GazeNet's best validation mean angular error was 9.03° (epoch 5),
versus 6.21° for pretrained ResNet18 (epoch 6). The selected ResNet18 obtained
7.40° mean / 6.92° median / 12.89° P90 on 2,841 held-out images. Its 15° direction
accuracy was 65.72%; the test has zero up and only five right examples under this
rule. Comprehensive independent webcam validation remains pending; the subsequent fixed-settings development recording is documented in the milestone above. See `docs/results/mpii_20261202/`
for the actual Kaggle metrics, configurations and histories. Gaze360 approval is
not required for this phase.

The downloaded result bundle's checkpoint hash and manifest fingerprint were
verified locally. An inference-only export removes optimizer/RNG state while
preserving the model weights and metadata; a CPU probe produced identical outputs.
The original training checkpoint is retained separately. `scripts/run_local_mpii.py`
opens the GUI with this export selected and two CPU threads; it does not start the
camera. Pass `--app-root` for the existing project containing the MediaPipe asset.

The actual downloaded archive is:

```text
C:\Users\mdkai\Downloads\doi-10.18419-darus-3240\MPIIFaceGaze\Data.zip
```

`Data.zip\Data` in Explorer is a folder inside that ZIP, not an extracted path.
The new preprocessor accepts either the ZIP itself or an extracted `Data` directory.

## 1. Input contracts and GUI

`gaze/preprocessing.py` owns the shared crop. All new checkpoints record their
`input_profile`, architecture and dataset metadata. An explicit conflicting GUI
profile is rejected. Old checkpoints without crop metadata require an explicit
selection instead of silently assuming full-face input.

| Checkpoint | GUI Model input | Geometry |
| --- | --- | --- |
| Existing `columbia_eye_best.pt` | Columbia eye (legacy checkpoint) | Same Haar detector and x=6–94%, y=22–53% eye crop as the prior diagnostic |
| New MPIIFaceGaze `best.pt` | Auto: checkpoint metadata | Four eye corners plus two mouth corners define an axis-aligned face crop |
| Old full-face project checkpoint | Legacy face checkpoint | Face bounding box |

The MPII crop uses the horizontal span of the four eye corners: 15% margin on each
side, top at mean eye y minus 45% span, bottom at lower mouth corner plus 35% span.
Out-of-frame crops are unavailable rather than clipped. Both training and inference
use OpenCV INTER_AREA resizing to 128×128, BGR→RGB and ImageNet mean/std. Offline
crops are stored as JPEG quality 95. Annotation landmarks in training and MediaPipe
landmarks at inference are still different measurement sources: shared geometry
does not eliminate this domain gap. Historical Columbia preprocessing is not fully
archived; exact parity with its original training detector remains to be verified.

For the Columbia GUI trial, select its legacy profile, start a consented session,
then click **Calibrate center (3 sec)** and look at the lens with a steady head.
Calibration needs at least ten stable, valid samples and can take longer if tracking
is interrupted. Calibration frames are unavailable in the timeline; the separate
benchmark excludes them from scored data. A new session starts uncalibrated.

The direction threshold defaults to 15 degrees. This is **not a validated Columbia
threshold**; the old eye model has compressed pitch predictions. Choose any revised
threshold using development recordings, freeze it before the test, and record it.
`towards camera` is the neutral/center class. Positive pitch means up. Left/right
refer to the unmirrored viewer image, not the participant's anatomical side.

## 2. MPIIFaceGaze labels and splits

The downloaded dataset readme specifies 28 annotation columns. The preprocessor
uses columns 4–15 for six 2D landmarks, 22–24 for face center, and 25–27 for target.

```text
camera_gaze = target_3d - face_center_3d
project_vector = normalize(camera_gaze) * [-1, -1, +1]
project axes: x = image-left, y = up, z = away from camera
```

These are raw camera-frame labels and axis-aligned crops. We do not apply the
official perspective-normalization procedure, undistortion or head-roll rotation.
No rotation is applied to the labels because none is applied to the image crop.
This is a **project holdout baseline, not the official leave-one-person-out benchmark**.
Do not compare the resulting error directly against published normalized LOPO scores.

| Split | Subjects | Accepted images |
| --- | --- | ---: |
| Train | p00–p10 | 29,980 |
| Validation | p11–p12 | 3,665 |
| Test | p13–p14 | 2,841 |
| Total | 15 disjoint subjects | 36,486 |

Of 37,667 annotations, 1,180 crops extended outside the image and one annotation
had an out-of-image landmark. The 1,181 rejections are recorded rather than hidden.
Filtering can bias coverage toward well-framed faces; evaluate deployment coverage
separately. Raw byte hashes guard against identical images across splits. A
`dataset.json` completion marker prevents training on unfinished preprocessing.

Run from the project root only if a fresh processed copy is needed:

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_mpiifacegaze.py --root "C:\Users\mdkai\Downloads\doi-10.18419-darus-3240\MPIIFaceGaze\Data.zip" --output data\mpii_full
```

An existing nonempty output folder is refused. For a quick plumbing check add
`--limit-per-subject 5` and use another output folder. That subset is marked
`smoke_test_only` and cannot produce a final evaluation report.

## 3. Kaggle setup

1. Keep the original dataset readme/license locally. Use private Kaggle inputs for
   the dataset and derived crops; do not publish images or checkpoints as unrestricted
   public data. The supplied dataset readme states CC BY-NC-SA 4.0 and requests citation.
2. Attach `gaze-training-code.zip` and either the prepared `mpii-processed.zip`
   (recommended; preparation already checked) or the original `Data.zip` to a new
   notebook. Do not attach both processed and raw alternatives unnecessarily.
3. Import `notebooks/MPIIFaceGaze_Kaggle.ipynb`. Select an available GPU accelerator.
   Enable Internet for missing Python packages and the first ImageNet weight download.
   Availability/quota depends on the Kaggle account; the notebook checks CUDA.
4. Run setup and the data-contract check first. Review split counts and GPU output.
5. Change `RUN_TRAINING = True` deliberately. Run the GazeNet baseline, then ResNet18.
   Both use the same 128×128 crops, manifests, split and seed. This initial experiment
   compares two complete model setups; it does not isolate architecture from pretraining.
6. Select the model with the lower **validation** mean angular error. Keep test
   evaluation disabled until model/threshold choices are frozen. Then set
   `RUN_FINAL_TEST = True` and score the selected checkpoint once.
7. Download the winning `best.pt`, both `config.json`/`history.jsonl` files,
   `comparison.json`, `test_metrics.json`, preprocessing report and dataset metadata.
   Record torch/torchvision versions and GPU model (saved by the setup cell).

Full training never starts merely from opening the notebook. Torch/torchvision are
supplied by Kaggle; `requirements-kaggle.txt` does not replace its CUDA wheel pair.
The two runs use one GPU sequentially; selecting two T4s does not automatically use
both. If batch 32 runs out of GPU memory, use 16 for **both new comparison runs**.

The updated preparation cell prints discovery, copying and validation stages. It
searches wrapper folders without recursively enumerating image directories, then
copies only manifest-listed images. Completed copies are reused after interruption;
new copies go through temporary files before replacement. Keep the working directory
when interrupting preparation and rerun this updated cell. Existing files from the
older copier are reused when their sizes match the source. Three synthetic tests
cover bounded discovery, partial-copy recovery/resume, ZIP input and path rejection;
Kaggle wall-clock speed has not been measured from the local development environment.

Run folders must be empty initially. To resume a run, restore its entire folder,
including `best.pt`, `last.pt` and history, into `/kaggle/working`; set `RESUME = True`.
`EPOCHS` is the total target. Preserve manifests, architecture, batch size, learning
rate, seed and `--pretrained` flag. Interrupted mid-epoch progress restarts from the
last completed epoch. Back up outputs using Kaggle notebook version/output saving
and downloads; a temporary runtime is not durable storage.

To rebuild the code archive after future tracked edits:

```powershell
.\.venv\Scripts\python.exe scripts\package_training.py
```

The packager includes Git-tracked code only. Stage new source files before packaging;
it never includes raw data, models, recordings, credentials or the virtual environment.

## 4. Frozen webcam test after training

Use development recordings to choose threshold and framing first. Freeze checkpoint
and threshold, then collect new recordings from multiple participants/conditions.
Use a separate initial center-calibration hold; do not reuse scored intervals to
recalibrate. Keep transition periods out of labelled test intervals and keep the
unavailable predictions **inside** scored holds. All five classes need multiple holds.

Record a consented session through the GUI and independently annotate timestamps
in a CSV using `configs/webcam_annotations.example.csv` as a schema. Its times are
examples, not a label file for an arbitrary video. Labels should describe the visible
gaze direction in the unmirrored image. Prompt-only labels must be marked as such:
being told to look up does not prove the participant actually did so.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_webcam.py --video sessions\your_recording.mp4 --annotations sessions\your_labels.csv --checkpoint models\mpii_best.pt --output runs\webcam_frozen_01 --threshold 15 --label-source independent-review
```

For an old Columbia checkpoint also pass `--input-profile columbia-eye-v1`.
Use `--label-source prompt-only` when there is no independent review.

Outputs include frame/time confusion matrices, class precision/recall, agreement,
unavailable frame/time rates and reasons, CPU inference latency, checkpoint/annotation/
video hashes and calibration reference. Calibration is excluded from scored metrics.
The evaluator reports CPU **processing** FPS on saved frames, not live capture FPS.
Live GUI sessions separately save processed-frames-per-source-second and estimator
throughput in exported metadata. Decoder, display and recording overhead differ.
For time coverage, a saved frame is trusted for at most 100 ms, matching the GUI
capture-gap policy. Longer timestamp gaps contribute unavailable time, without
inventing extra observed frames in the frame confusion matrix.

Angular error on a webcam video requires independently known 3D target vectors.
Leave optional x/y/z fields blank when unavailable: the report emits null angular
error rather than inventing angles from direction prompts. Dataset evaluation still
reports mean/median/P90 angular error from the real dataset vectors.

## 5. RT-GENE and later experiments

RT-GENE is the next separate experiment after freezing the MPII baseline on 3 December. Its adapter and training are not implemented yet. Obtain its authorized
data and inspect annotations, head normalization, eye/face inputs and subject IDs
before writing an adapter. Do not pass its files through the MPII parser or mix raw
labels. Align camera-vector conventions, validate crop parity and subject splits,
then measure within-dataset and cross-dataset performance separately. Neither RT-GENE
training nor an accuracy improvement is claimed in this update.

Dataset references: [MPIIFaceGaze archive](https://doi.org/10.18419/darus-3240),
[MPIIGaze project](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild).
Refer to the dataset's own readme and papers for attribution and license terms.
