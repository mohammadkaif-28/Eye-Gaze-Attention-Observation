# Eye Gaze & Visual Attention Observation

**A desktop research prototype for coarse gaze estimation, timestamped observations and video-assisted review.**

**Developer:** MD Kaif  
**Progress updated:** 27 November 2026  
**Stage:** Desktop prototype built; Columbia eye-crop model trained; webcam calibration and application integration in progress.

## Project overview

The project aims to estimate where a visible participant is looking in a room and
record coarse directions over time. The desktop workflow supports webcam/video
input, quality checks, timestamped intervals, session summaries and separate human
review annotations. The current model-development focus is **up, center and down**;
the baseline application also exposes left, right and towards-camera labels.

The intended output is an observation aid. Gaze direction alone does not establish
attention, eye contact, engagement or a diagnosis. Person/object target attribution
and clinical validation are outside the completed work.

## Progress at a glance

| Workstream | Status | Work completed | Remaining work |
| --- | --- | --- | --- |
| Environment | Completed locally | Python 3.12 environment, application dependencies and face-landmarker asset installed | Maintain reproducible dependency/configuration records |
| Desktop application | Implemented; initial use tested | PySide6 interface, webcam/video analysis, local recording and session summaries | Complete the manual acceptance checklist |
| Landmark baseline | Implemented and exercised | Coarse directions, quality gates and explicit unavailable intervals | Reduce unstable estimates and investigate capture gaps |
| Review and export | Implemented | Timestamped timeline, JSON/CSV export, SQLite storage and separate reviewer annotations | Verify all review, reopen and export workflows end to end |
| Columbia experiments | Training completed | Compared face-crop and eye-crop approaches using Kaggle GPU training | Archive notebooks, split definitions and full experiment reports |
| Eye-crop checkpoint | Available locally | `models/columbia_eye_best.pt`; checkpoint validation mean angular error **7.92 degrees** | Evaluate on an independent held-out test set |
| Webcam calibration | Implemented in a separate test script | Center-reference calibration, relative-pitch display, eye-crop preview and CSV logging | Resolve inconsistent direction ordering and calibration drift |
| Eye-crop GUI integration | Pending | Experimental script is separate from the desktop estimator | Share the correct crop, calibration and direction rules with the main app |
| Gaze360 | Access pending at last update | Access requested; preprocessing/training/evaluation scripts prepared | Obtain authorised data, verify its layout, preprocess, train and evaluate |
| Final validation | Pending | Initial local trials and automated core/synthetic checks performed | Multi-person evaluation, performance measurements and acceptance report |

## Work completed and development decisions

### 1. Built the desktop observation workflow

- Implemented webcam and saved-video input with a PySide6 interface.
- Added local session recording, timestamped observations and SQLite persistence.
- Added per-direction duration summaries and explicit unavailable time.
- Implemented playback review, separate human annotations, and JSON/CSV export.
- Added checks for missing/multiple faces, poor lighting, blur, unreliable pose and
  eye visibility. Unreliable frames are not automatically treated as looking away.
- Fixed the observed recording encoder issue by matching the MPEG4 codec and frame
  time bases to millisecond timestamps.

### 2. Tested the landmark baseline

Early webcam tests showed useful horizontal responses, but upward gaze was often
reported as towards-camera or right. This motivated a trained-model experiment
instead of treating the heuristic output as established accuracy.

One initial 22.938-second session contained 17.586 seconds of analysable output and
5.352 seconds of unavailable output: **76.7% tracking coverage**. Coverage measures
how much time received a valid estimate; it does not measure prediction correctness.

### 3. Used Columbia while awaiting Gaze360

Rather than blocking development on dataset approval, experiments continued with
the Columbia Gaze Dataset. Training was run on Kaggle GPU resources; the local
8 GB RAM, CPU-only laptop was used for application development and webcam testing.

The first experiment used face crops. The next focused the model input on the eye
region to improve sensitivity to vertical gaze. Both use this project's lightweight
single-frame `GazeNet`, which predicts a normalised 3D gaze vector.

### 4. Trained the eye-crop model

The experimental crop uses approximately **6%-94% of face-box width** and
**22%-53% of face-box height**, resized to **128 x 128**. The trained checkpoint was
downloaded from the Kaggle eye-crop run and saved as `columbia_eye_best.pt`.

### 5. Added a controlled webcam calibration test

`scripts/eye_pitch_test.py` loads the eye-crop checkpoint, detects a frontal face
with an OpenCV Haar cascade and displays the actual model input. It collects a
three-second center reference, then prompts repeated center/up/center/down holds.
Each prompted hold collects two seconds of predictions after pressing Space.

```text
center_reference = median(predicted pitch during center calibration)
relative_pitch = predicted_pitch - center_reference
```

The CSV records the **requested target** and median relative pitch for each hold.
It does not currently export an independently predicted direction class. A row
labelled `UP` means the participant was prompted to look up, not that the model
successfully classified the sample as up.

## Experimental results

### Columbia model evaluation

| Measurement | Face-crop baseline | Eye-crop checkpoint |
| --- | ---: | ---: |
| Reported validation mean angular error | Approximately 12.06 degrees | **7.92 degrees** |
| Validation median angular error | Not retained in the comparison summary | **7.81 degrees** |
| Validation 90th-percentile angular error | Not retained in the comparison summary | **12.60 degrees** |
| Validation sample count | To be recorded with the original run | **168** |
| Selected checkpoint epoch | To be recorded with the original run | **13** |

The eye-crop values above were verified from the locally saved checkpoint metadata
on 27 November 2026. The face-crop comparison value comes from the earlier experiment
summary; its original run configuration and split manifest still need to be archived.
The two reported means differ by approximately **4.14 degrees**, or **34.3% relative
error reduction**. Confirm identical evaluation samples before treating this as a
fully controlled comparison. These are validation results, not final test accuracy.

A separate earlier face-crop frontal test reported 183 samples with mean/median/P90
angular errors of 12.106/11.801/17.872 degrees. That test is a different result set
and should not be substituted for the validation baseline in the table.

### Latest available local webcam CSV

The saved retest `eye_pitch_20261123_113801.csv` contains 17 prompted holds: four
complete center/up/center/down rounds and one additional center hold.

| Prompted target | Holds | Median relative pitch | Range |
| --- | ---: | ---: | ---: |
| Center | 9 | +1.011 degrees | -0.799 to +3.199 degrees |
| Up | 4 | +0.379 degrees | -0.648 to +1.698 degrees |
| Down | 4 | +1.237 degrees | +0.473 to +3.765 degrees |

These values overlap, and down has a larger median pitch than up in this recording.
They do not yet support a stable positive-up/negative-down decision rule. Earlier
qualitative tests appeared promising, but the saved retest shows that calibration,
crop alignment, coordinate signs and head movement need further investigation.
The cause is not established by this CSV alone.

**Current conclusion:** eye-crop dataset validation improved, while reliable
webcam up/center/down classification remains under validation. No webcam accuracy
percentage or final five-direction accuracy is claimed.

## Architecture and integration status

| Path | Current processing | Output |
| --- | --- | --- |
| Desktop application (`main.py`) | MediaPipe face/eye landmarks and quality checks; heuristic or optional checkpoint inference | Coarse direction intervals, summary, recording and review |
| Eye-crop experiment (`scripts/eye_pitch_test.py`) | Haar face detection, eye-region crop, trained GazeNet, center calibration | Relative pitch, prompted targets and local CSV |
| Training/evaluation | Prepared image manifests, GazeNet, cosine-vector loss and angular-error evaluation | Checkpoints and metrics |

**Integration gap:** the inspected desktop estimator still passes a full face crop
to its trained predictor. The separate test script uses the eye crop and center
calibration. Selecting the Columbia eye-crop checkpoint in the existing GUI alone
does not reproduce the experimental pipeline. Crop geometry, detector behaviour,
pitch conventions and calibrated labels must be aligned before that integration
can be marked complete.

## Repository guide

| File or directory | Purpose |
| --- | --- |
| `main.py` | Desktop application entry point |
| `gaze/ui.py` | Interface, recording and session review |
| `gaze/vision.py` | MediaPipe estimator and observation quality checks |
| `gaze/core.py` | Timeline construction and summaries |
| `gaze/storage.py` | Local session persistence and exports |
| `gaze/video.py` | Video/camera frame timing |
| `gaze/learning.py` | GazeNet, checkpoint loading and angular-error utilities |
| `scripts/eye_pitch_test.py` | Standalone calibrated eye-crop webcam experiment |
| `scripts/preprocess_gaze360.py` | Preprocessing for the expected official Gaze360 layout |
| `scripts/train.py` / `scripts/evaluate.py` | Training, resume and evaluation |
| `scripts/download_model.py` / `scripts/doctor.py` | Face-landmarker download and environment checks |
| `tests/` | Automated checks and manual acceptance checklist |
| `models/` | Local model assets; weights are excluded from Git |
| `sessions/` | Local recordings, observations and experimental CSVs; excluded from Git |

This guide reflects the inspected local project. The Columbia Kaggle notebook,
preprocessing code and experiment manifests still need to be added for complete
training reproducibility. The Gaze360 preprocessor is not a Columbia preprocessor.

## Run locally

### Set up Python 3.12

Run these commands from the project directory in PowerShell. If the environment
already exists, reuse it rather than recreating it.

```powershell
# Install uv only if it is not already available.
python -m pip install uv
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-training.txt
.\.venv\Scripts\python.exe scripts\download_model.py
.\.venv\Scripts\python.exe scripts\doctor.py
```

These manual commands also avoid the unsigned `setup.ps1` execution-policy issue.
For download timeouts, set `$env:UV_HTTP_TIMEOUT = "120"` and retry the install.
The MediaPipe `.task` asset detects landmarks; it is separate from the trained gaze
checkpoint. A missing `train.csv` before dataset preparation is expected.

### Launch the desktop baseline

```powershell
.\.venv\Scripts\python.exe main.py
```

Confirm permission to process the participant's session. Leave the optional trained
model field blank to use the landmark baseline. Direction labels use the unmirrored
viewer image; image-left is not the participant's anatomical left.

### Run the eye-crop experiment

Place the compatible checkpoint at `models/columbia_eye_best.pt`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\eye_pitch_test.py
```

The current script expects the project under
`~/Desktop/Eye-Gaze-Attention-Observation` and uses camera index 0. Making both
configurable is pending. Face the camera with front lighting; press Space to start
each hold and Q to exit. Inspect the eye-crop preview and the generated
`sessions/eye_pitch_*.csv`. The script does not yet implement the desktop quality
gates or a validated three-class direction threshold.

### Run automated checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The earlier prototype verification passed 11 core/synthetic tests covering timeline
logic, storage, coordinates and a synthetic preprocessing/train/resume cycle. This
is historical evidence, not a fresh test run for this documentation update. It does
not validate the eye-crop webcam experiment. See `tests/MANUAL_ACCEPTANCE.md` for
application-level checks.

## Remaining work and acceptance criteria

| Priority | Next task | Evidence required to mark complete |
| --- | --- | --- |
| P1 | Resolve vertical-gaze inconsistency | Repeat complete controlled trials; verify crop, pitch sign and within-round up/center/down separation |
| P1 | Integrate the eye-crop pipeline into the desktop app | Shared preprocessing and calibration; matching predictions for the same input; correct labels in timeline/export |
| P1 | Choose and validate direction thresholds | Tune on calibration/validation recordings, then report confusion matrix, per-class precision/recall and unavailable rate on separate tests |
| P1 | Archive Columbia experiments | Notebook/preprocessing code, subject-level split manifests, seed, configuration and aggregate metrics committed |
| P2 | Test generalisation | Separate participants, lighting, camera distances and head poses; record failures as well as successful cases |
| P2 | Measure runtime behaviour | FPS, inference latency, capture gaps and memory measured on the target CPU laptop |
| P2 | Complete application acceptance | Verify recording, playback, saved-video analysis, reviewer persistence, session reopening and both export formats |
| P2 | Train/evaluate on Gaze360 when available | Authorised data, validated preprocessing, documented splits and independent test results |
| P3 | Prepare the final demonstration | Reproducible setup, representative demo, results report and explicit limitations |

Work on calibration, integration and evaluation can continue while Gaze360 approval
is pending. Gaze360 training is a planned experiment; improvement on the target
camera must be measured rather than assumed.

## Known limitations

- Current results are preliminary and do not establish room-wide reliability.
- Eye-crop validation error is not interchangeable with webcam classification accuracy.
- The latest CSV records prompted targets, not independently annotated gaze or
  predicted class labels; it cannot directly provide a confusion matrix.
- Face detection/crop differences between training and inference can affect results.
- Calibration can drift with head/camera movement; robustness is not yet established.
- The application handles one visible participant and does not identify a specific
  person or determine which person/toy/object is being viewed.
- Tracking quality is heuristic, not a calibrated probability of gaze correctness.
- The model is a custom single-frame CNN, not the original temporal Gaze360 network;
  original Gaze360 pretrained weights are not interchangeable with its checkpoints.
- Audio review, calibrated target attribution and clinical validation are not complete.

## Data handling and progress tracking

Keep datasets, trained weights, raw observation exports, recordings and credentials
out of Git. Share code, aggregate results, experiment settings and documentation.
Local storage is not encrypted by the application. Follow the applicable dataset
terms and obtain participant permission before recording or sharing a demo.

For each update, record **what changed, how it was tested, what the results showed,
and what remains unresolved**. Link commits and experiment reports from this README
as they become available. This makes progress reviewable without relying on an
unsupported overall completion percentage.
