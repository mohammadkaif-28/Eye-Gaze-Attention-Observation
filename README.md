# Eye Gaze & Visual Attention Observation

A desktop research prototype that estimates coarse gaze direction, records timestamped observations, and supports video-assisted human review.

**Developer:** MD Kaif | **Progress updated:** 3 December 2026

**Current milestone:** MPIIFaceGaze baseline frozen for comparison. **Next experiment: RT-GENE, with training on Kaggle.** RT-GENE preprocessing and training have not started yet.

The application runs locally on an 8 GB RAM CPU laptop. Dataset training runs on Kaggle GPU resources. Gaze direction is an observation aid; it does not measure attention, engagement, eye contact or diagnosis.

## Team-leader progress summary

| Area | Completed and verified | Current status / next work |
| --- | --- | --- |
| Desktop workflow | Webcam/saved-video analysis, local recording, interval timeline, SQLite sessions, playback, JSON/CSV export and separate human reviews | Implemented; full manual acceptance checklist remains open |
| Input alignment | Versioned crop profiles, shared training/inference geometry, coordinate checks and explicit legacy Columbia eye-crop selection | Implemented and regression tested; annotation vs MediaPipe landmark domain gap remains |
| MPIIFaceGaze preprocessing | ZIP/extracted input, rejection reports, subject-separated splits, completion marker and dataset fingerprint | **36,486 accepted images; completed** |
| Kaggle experiments | GazeNet baseline compared with ImageNet-initialized ResNet18; validation-only model selection | **Completed; ResNet18 selected** |
| Held-out MPII evaluation | 2,841 images from unseen test subjects; angular metrics and direction confusion matrix archived | **7.40 deg mean angular error**; project holdout, not official LOPO |
| Local integration | Verified result import, compact inference checkpoint, metadata-aware GUI loading and CPU inference | Completed; model weights unchanged during webcam fixes |
| Calibration and timing | Selected recorded-video calibration, live calibration, angle diagnostics, buffered-frame timestamp fix | Implemented; regression tests pass |
| Eye visibility | Original conservative policy plus opt-in trained-model aperture policy | Experimental; improves coverage, with down-gaze/blink limitations |
| Fresh recording review | One 87.98-second recording, fixed settings, sampled visual review and confirmed participant intent | **93.61% post-calibration coverage**, not accuracy; second development recording deferred |
| Automated verification | 42 tests covering core behavior, preprocessing, calibration, visibility, recording and evaluation | **42/42 passed on 3 December 2026** |
| RT-GENE | Agreed as the next separate dataset experiment | Adapter, subject splits, Kaggle training and evaluation **pending** |
| Final generalization study | Evaluation tooling exists | Untouched recordings, multiple people/conditions and fully labelled accuracy evaluation pending |

## MPIIFaceGaze experiment and improvement matrix

### Data and evaluation protocol

| Split | Subjects | Accepted images |
| --- | --- | ---: |
| Train | p00-p10 | 29,980 |
| Validation | p11-p12 | 3,665 |
| Test | p13-p14 | 2,841 |
| Total | 15 disjoint subjects | **36,486** |

Of 37,667 annotation rows, **1,181 were rejected**: 1,180 out-of-frame crops and one out-of-image landmark. Identity and source-image checks prevent overlap across splits. This is `project-holdout-v1-not-official-LOPO`: axis-aligned 128 x 128 face crops and camera-frame labels, not the official perspective-normalized leave-one-person-out benchmark.

### Controlled model comparison on the same validation split

| Metric | GazeNet baseline | ResNet18 + ImageNet initialization |
| --- | ---: | ---: |
| Selected epoch | 5 | 6 |
| Validation images | 3,665 | 3,665 |
| Mean angular error, degrees | 9.034 | **6.209** |
| Median angular error, degrees | 8.222 | **5.695** |
| P90 angular error, degrees | 16.233 | **11.090** |

**Mean validation error decreased by 2.826 degrees (31.28% relative reduction).** Lower angular error is better. Both runs use the same prepared data and subject split. This compares the complete model setups; it does not isolate architecture from pretraining. The winning checkpoint was chosen using validation only, then evaluated on the held-out test set.

| Selected ResNet18 held-out test metric | Result |
| --- | ---: |
| Images | 2,841 |
| Mean angular error | **7.404 deg** |
| Median angular error | 6.916 deg |
| P90 angular error | 12.887 deg |
| Derived direction accuracy at the frozen **15-degree dataset rule** | **65.72%** (1,867 / 2,841) |

The direction bins contain **565 left, 5 right, 0 up, 916 down and 1,355 towards-camera examples**. The 65.72% score therefore does not establish balanced five-direction performance. Dataset crops also bypass webcam detection/visibility gates. GazeNet was not scored on the held-out test for this comparison.

Evidence: [model selection](docs/results/mpii_20261202/comparison.json), [test metrics and confusion matrix](docs/results/mpii_20261202/test_metrics.json), [GazeNet history](docs/results/mpii_20261202/gazenet/history.jsonl), [ResNet18 history](docs/results/mpii_20261202/resnet18_imagenet/history.jsonl), [Kaggle environment](docs/results/mpii_20261202/environment.json).

### Webcam and saved-video development results

**Coverage = time with an accepted direction estimate / observation time after calibration.** It is not prediction accuracy. Rows in the app are variable-duration intervals, not individual frames.

| Trial / change | Before | After / finding | What the comparison supports |
| --- | --- | --- | --- |
| Early manual development trials | 13/39, 14/31, 13/56 correct table intervals reported by developer | 40/126 = 31.75% pooled interval agreement | Initial weakness; unequal-duration rows and incomplete labels prevent a frame/time accuracy claim |
| Calibration and direction threshold, 42.62-second development recording | Up compressed into center; horizontal predictions near 15-degree boundary; close framing caused crop rejection | Explicit lens calibration and a **10-degree development threshold** recovered selected up/right holds; crop failures documented | Diagnostic improvement on inspected data; no complete accuracy score |
| Eye-visibility gate, same 47.49-second recording | Conservative policy: 25.13 s available, 17.33 s unavailable; **59.18% coverage** | Experimental policy: 37.36 s available, 5.10 s unavailable; **87.99% coverage** | **+28.81 percentage points coverage** on the same development clip; down/right recovered, very-low-opening left remained unavailable |
| User rerun of that 47.49-second recording | Experimental diagnostic replay | Exported summary and intervals matched exactly | Reproducibility, not an independent test |
| Fresh 87.98-second recording, unchanged settings | Separate recording after freezing the candidate settings | 77.68 s available / 82.98 s post-calibration observation; **93.61% coverage** | Sustained five-direction holds align with sampled review; one participant, no complete ground truth |

The 47.49-second recording informed the changed eye gate. The 87.98-second recording is a separate fixed-settings development check; its 93.61% cannot be treated as a controlled improvement over 87.99% because the recording differs. No model retraining occurred between these webcam trials.

### Latest fresh-video review: successes and failures

Settings: `resnet18-v1`, `landmarks6-face-v1`, **10-degree threshold**, `trained-aperture-v1-experimental`, center calibration **0-5 seconds**. Processed **2,641 frames**, exported **49 intervals**. Left/right refer to the unmirrored viewer image, not the participant's anatomical side.

| Reviewed portion | Reference / confirmed action | Machine output | Interpretation |
| --- | --- | --- | --- |
| 8-15 s | Participant confirmed looking at phone screen | Mixed center/down | Not a lens-center reference; target angle unknown, so correctness is not established |
| 17-26 s | Visibly up in sampled review | Up 9.00 s | Sustained up response |
| 27-33 s | Center-like | Towards camera 6.00 s | Stable center response |
| 34-38 s | Participant confirmed down, **not intentional closure** | Down 0.50 s; unavailable 3.50 s | **Down-gaze coverage failure: 87.5% unavailable in this window** |
| 38-47 s | Visibly down | Down 8.90 s; unavailable 0.10 s | Down works when eye opening is sufficient |
| 54-64 s | Image-right | Right 10.00 s | Sustained horizontal response |
| 70-77 s | Image-left | Left 7.00 s | Left works in this better-visible segment; does not resolve all left cases |
| 78-82 s | Center-like | Towards camera 4.00 s | Stable center response |
| Around 82-88 s | Four eye closure/reopening sequences | Four short down predictions, **0.80 s total**, around reopening | Apparent blink-recovery artifacts remain |

The report's total unavailable time is **10.30 seconds**, including **5.00 seconds of calibration**. Actual post-calibration unavailable time is **5.30 seconds**: 4.83 s eye-opening rejection and 0.47 s unconfirmed transitions. Reported estimator throughput is **30.05 FPS**, excluding capture, encoding and display; this is not a measured end-to-end live GUI FPS claim.

Evidence: [fresh-recording review](docs/FRESH_VIDEO_88SEC_20261203.md), [aggregate metrics](docs/results/mpii_20261202/fresh_video_88sec_20261203.json), [47-second gate experiment](docs/FRESH_VIDEO_REVIEW_20261203.md), [42-second diagnostic](docs/VIDEO_REVIEW_42SEC_20261202.md).

## Implementation delivered

| Change | Problem addressed | Evidence / implementation |
| --- | --- | --- |
| Shared crop and checkpoint input profile | GUI full-face input could mismatch Columbia eye-trained weights | `gaze/preprocessing.py`, explicit legacy profiles, crop parity tests |
| MPII-specific preprocessing | Dataset labels, coordinate signs and input geometry require an explicit contract | `scripts/preprocess_mpiifacegaze.py`, subject manifest, rejection/completion reports |
| Repeatable Kaggle workflow | Upload/preparation delays, interrupted copies and reproducible model comparison | Resume-aware preparation, private processed inputs, notebook, guarded train/test cells |
| ResNet18 regression support | Compare lightweight model with pretrained backbone | `gaze/learning.py`, `scripts/train.py`; validation-only selection |
| Checkpoint import verification | Ensure local inference uses the selected Kaggle model | Hash/fingerprint/metadata checks and identical CPU probe after removing optimizer state |
| Camera timestamp fix | Buffered startup frames caused overlapping/zero-duration intervals | High-resolution capture clock, millisecond coalescing, recording round-trip tests |
| Explicit video calibration | Saved clips lacked a separate center reference | Whole selected interval excluded; failure blocks scoring; separate live calibration |
| Raw/relative angle diagnostics | Hard to distinguish model bias, threshold effects and tracking rejection | GUI angles, calibration status, eye aperture and recorded settings |
| Versioned eye visibility | Original opening/iris gates blocked trained-model down/side estimates | Default conservative policy retained; opt-in perpendicular-aperture experiment |
| Frozen recording evaluator | Need honest comparison with ground-truth labels | Time/frame confusion matrices, unavailable rates, processing FPS, optional known-vector angular error |

Earlier work also implemented MPEG4 timestamp handling for the recording encoder, local session review/export, and Columbia face-vs-eye-crop experiments. The historical Columbia validation means were approximately **12.06 vs 7.92 degrees**; the original split comparison is incomplete, so these are not directly comparable to MPII. [Historical Columbia results and limitations](docs/COLUMBIA_EXPERIMENT_HISTORY.md).

## Verification and remaining limitations

**42 automated tests passed on 3 December 2026**, including crop/coordinate contracts, subject/image leakage, synthetic preprocessing/train/resume, calibration exclusion/failure, eye visibility, recording timestamps, timeline gaps, storage/export and evaluator accounting. These verify implementation behavior, not model accuracy. Dataset training was not rerun locally. [Verification record](docs/verification_20261203.json).

Remaining limitations:

- Narrow eyelids during actual down gaze can cause unavailable output; lowering the gate indiscriminately can admit unreliable estimates.
- Brief false down predictions appear after eye reopening; blink rejection/recovery is not validated across people.
- Current webcam evidence is development review of one participant. Fully annotated, multi-person five-direction accuracy and known-vector webcam angular error are not available.
- Calibration can drift with head/camera movement. Shared crop geometry does not eliminate dataset-to-camera domain differences.
- The default is still `conservative-v1` with a 15-degree threshold. Published experimental video results require the explicit settings above.
- Full live FPS, memory use, manual application acceptance, target/person/object attribution and clinical validation remain pending or outside this milestone.

## Next milestone: RT-GENE

**Decision:** preserve the current MPII checkpoint, metrics and experimental settings as a baseline; move forward without requiring another development video. One fresh recording was reviewed; the initially proposed second recording was deferred. This is a development milestone, not final acceptance.

| Sequence | Planned work | Completion evidence |
| --- | --- | --- |
| 1 | Obtain RT-GENE and inspect its annotations, subject IDs and image variants | Documented input inventory and dataset terms |
| 2 | Build a dedicated adapter; verify gaze signs, normalization, crop and inference compatibility | Sample label/crop checks and regression tests |
| 3 | Freeze subject-separated train/validation/test splits | Manifests and leakage checks; no random neighboring-frame split |
| 4 | Train a separate RT-GENE experiment **on Kaggle** | Configurations, environment, histories and validation-selected checkpoint |
| 5 | Evaluate on held-out RT-GENE data | Mean/median/P90 angular error and direction metrics with class support |
| 6 | Compare models on the same untouched recordings and CPU setup | Time-weighted direction agreement, unavailable rate, blink behavior and runtime |

Do not combine MPII and RT-GENE before aligning label/input conventions. Within-dataset scores from different protocols are not directly comparable; shared deployment tests will determine whether RT-GENE helps this application. A new dataset does not automatically fix eye-visibility gates or guarantee higher accuracy. **No RT-GENE training or results are claimed yet.**

Official references: [RT-GENE repository](https://github.com/Tobias-Fischer/rt_gene), [RT-GENE dataset](https://zenodo.org/records/2529036), [MPIIFaceGaze archive](https://doi.org/10.18419/darus-3240). Gaze360 access remained pending at the last user update; it is not blocking this phase.

## Run and reproduce

From the repository root in PowerShell, reuse the existing Python 3.12 environment or set it up:

```powershell
python -m pip install uv
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-training.txt
.\.venv\Scripts\python.exe scripts\download_model.py
.\.venv\Scripts\python.exe scripts\doctor.py
```

For package-download timeouts, set `$env:UV_HTTP_TIMEOUT = "120"` before retrying. The face-landmarker `.task` asset is separate from the trained gaze checkpoint. A missing training manifest before preprocessing is expected.

```powershell
# Landmark baseline, or select a compatible checkpoint in the GUI:
.\.venv\Scripts\python.exe main.py

# MPII development settings, after placing the verified inference weights at models/mpii_resnet18.pt:
.\.venv\Scripts\python.exe scripts\run_local_mpii.py --app-root . --threshold 10 --eye-visibility trained-aperture-v1-experimental

# Automated implementation checks:
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The launcher opens the GUI; it does not start the camera. For saved-video calibration, explicitly select a known lens-fixation interval; the reviewed recordings used 0-5 seconds. Do not reuse scored samples as calibration. Experimental eye visibility requires a trained model.

Weights and datasets are not in Git. Import your downloaded Kaggle bundle using `scripts/import_kaggle_results.py --archive <results.zip> --output <new-folder>`, then place its verified inference export at `models/mpii_resnet18.pt`. Full instructions: [MPII preparation and Kaggle guide](docs/MPIIFACEGAZE_KAGGLE.md), [notebook](notebooks/MPIIFaceGaze_Kaggle.ipynb), [experimental eye policy](docs/EYE_VISIBILITY_EXPERIMENT.md).

## Repository and evidence map

| Path | Purpose |
| --- | --- |
| `gaze/` | Desktop UI, estimators, calibration, input profiles, timeline, video I/O and storage |
| `scripts/preprocess_mpiifacegaze.py` | Dedicated MPII preprocessing |
| `scripts/train.py`, `scripts/evaluate.py` | Model training, resume and held-out dataset evaluation |
| `scripts/evaluate_webcam.py` | Score labelled recordings with calibration excluded |
| `scripts/prepare_kaggle_data.py`, `scripts/package_training.py` | Resume-aware data preparation and code-only packaging |
| `scripts/import_kaggle_results.py`, `scripts/run_local_mpii.py` | Verified local checkpoint import and application launch |
| `configs/`, `notebooks/` | Split definitions, annotation template and Kaggle experiment |
| `docs/results/mpii_20261202/` | Configurations, training histories, dataset metrics and aggregate video reviews |
| `docs/MPII_MILESTONE_20261203.md` | Dated milestone, decisions and remaining work for progress tracking |
| `tests/` | Automated tests and manual acceptance checklist |

Datasets, checkpoints, source videos, raw session JSON, screenshots, sessions and credentials remain outside Git. Only source code, tests, aggregate metrics and documentation are published. Historical reports are dated snapshots; the latest status is this README and the December 3 milestone. Local session storage is not encrypted by the application.
