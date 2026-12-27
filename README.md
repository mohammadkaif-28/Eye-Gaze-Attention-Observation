# Eye Gaze & Visual Attention Observation

A desktop research prototype that estimates coarse gaze direction, records timestamped observations, and supports video-assisted human review.

**Developer:** MD Kaif | **Progress updated:** 27 December 2026

The desktop application analyses recorded video or a webcam session, estimates coarse gaze direction and exports timestamped intervals for review. Gaze direction alone cannot establish attention or eye contact.

## Development results | 27 December 2026

**ResNet18 ONNX FP32 remains the gaze reference.** Three participants contributed development recordings. The results below cover different subsets. The calibration settings and eye-state rules were developed using these recordings, so they still need independent validation.

| Experiment | Observed result | Decision |
| --- | --- | --- |
| Five-point calibration | In one recording, 22.83 of 24 selected, confirmed seconds matched the intended direction (95.12%). The remaining 1.17 s were unavailable. | Keep experimental. This measures time on selected holds, not overall model accuracy. |
| Separate calibration and scoring | On another recording, a later upward hold improved from 0/6 to 6/6 s. Down stayed at 5/5 s. | Check for false side glances during expressions. |
| Portrait processing | At 720 px height, 88/120 down-calibration frames passed vs 11/120 at 480 px. The full 2,171-frame replay completed. | Retain the 60% minimum and log rejection reasons. |
| Eye-state trial | During 4 s of confirmed open-eye downward gaze, false closed time fell from 4.00 s to 0.07 s. Another 0.15 s was uncertain. | Review the remaining false blink. Keep gaze and original Homefy labels independent. |
| Separate RT-BENE CNN pilot | 5,997 training pairs across three subjects. One validation subject, 1,810 pairs, 21 true positives, 359 false alarms and 8 missed blink labels. | Precision 5.53%, recall 72.41%, F1 10.27%. Excluded from the GUI. |

**Verification:** 87 automated tests passed with `python -m unittest discover -s tests`. Replay preserved the original gaze intervals and Homefy events on the portrait recording. [Eye-state method and reproduction](docs/HOMEFY_INTEGRATION.md#blink-and-downward-gaze-experiment) | [RT-BENE pilot script](scripts/rtbene_pilot.py)

## Five-point calibration for recorded video (experimental)

With a trained checkpoint, select **Five-point calibration** and **Set hold times...** to enter five known targets. Only frames after the final hold count towards the test. The saved JSON includes a separate `post_calibration_summary`. Keep this option off for the fixed-threshold baseline. [Recording schedule, method and limitations](docs/HOMEFY_INTEGRATION.md#five-point-calibration-for-recorded-video-experimental)

Enable **Auto stable holds (2 s)** to search within each labelled range in 0.1 s steps. Leave it off to use the full manual holds. Check the order and times against the recording first. The app cannot infer the intended target from an arbitrary video. Scoring starts after the last original range even if a shorter hold ends early.

The experimental selector filters poor tracking, possible blinks using both eye openings, and angular outliers. It requires at least 10 retained frames, 75% coverage by frame count, 1.6 s of span, no gap above 0.35 s, 90th percentile angular spread at most 6 degrees and drift at most 4 degrees. It ranks qualifying windows by spread, drift and missing fraction, then checks target separation. If selection fails, check **Set hold times...** or repeat the recording. Do not borrow scored frames for setup. The session summary shows the chosen times. JSON under `metadata.five_point_calibration` includes original `search_windows_seconds`, selected `windows_seconds` and `selection` diagnostics.

## Combined video analysis with Homefy | 22 December 2026

Select **Homefy (video)** and **Analyse video** to run both modules on a single recorded video. One MediaPipe face detector supplies landmarks to both modules. The saved session includes gaze intervals, frame-level eye states and facial events. Manual CSV import is optional. Webcam analysis remains gaze-only.

[Setup, compatibility patch and experiment details](docs/HOMEFY_INTEGRATION.md)

| Development check | Result |
| --- | --- |
| Timeline alignment | All 3,978 frames matched across two recordings |
| Center calibration | Up-labelled time increased from zero to 4.37 s and 13.00 s in separate recordings |
| Horizontal threshold experiment | On a confirmed 5 s rightward hold, matching time rose from 0 to 4.97 s. The GUI now offers an experimental 10° horizontal / 15° vertical preset. The baseline remains 15° on both axes. |
| Open eyes while looking down | Homefy reported both eyes closed for 10.14 of 11 confirmed seconds. Keep the two outputs independent pending validation. |

These are development observations. Independent participant testing and Raspberry Pi measurements remain open.

**Gaze baseline.** ResNet18 runs in the GUI through ONNX Runtime on a Windows laptop CPU. On the project's participant-separated MPIIFaceGaze holdout, its mean angular error was **7.404 degrees**. Across 2,841 test images its ONNX export reproduced all PyTorch direction labels. Supervised and distilled MobileNet models also passed export verification. ResNet18 remains the accuracy reference. [Model comparison](docs/results/distillation_20261206/three_model_comparison.csv) · [FP32 conversion results](docs/ONNX_FP32_RESULTS_20261210.md)

### What the laptop measurements cover

| ResNet18 FP32 measurement | Result | Included work |
| --- | ---: | --- |
| Model forward, PyTorch / ONNX | 22.78 / 12.65 ms | Same prepared inputs, batch 1, two CPU threads |
| ONNX recorded video, headless | **26.54 FPS** | Decode, resize, landmarks, gaze, calibration and timeline. Three passes of 2,641 frames: 22.95, 27.39 and 30.33 FPS |
| ONNX recorded video, GUI | **19.69 FPS** | One 88-second recording, 2,641 frames, preview updates, session save and JSON export; 49 intervals |
| GUI process peak memory | **615.88 MiB** | Whole test process during that recorded-video run |

The earlier PyTorch headless run measured 17.11 FPS. Runs occurred in separate sessions under uncontrolled background load. Live capture and target-board measurements are pending. [ONNX video benchmark JSON](docs/results/onnx_fp32_20261210/resnet18/video_cpu.json)

### What participant testing revealed

The GUI accepts project FP32 ONNX exports and records the gaze runtime with the session. A known lens-facing interval provides a personal center reference. The optional **Eyes: at least one open (experimental)** setting allows inference when one eye passes the aperture checks. The trained model still receives its normal face crop.

| Comparison on development recordings | Observed result |
| --- | --- |
| First participant, confirmed down gaze for 6.5 s | Requiring both eyes to pass left all 6.5 s indeterminate. Allowing one passing eye recovered all 6.5 s as down; two visually checked closed-eye samples stayed indeterminate. |
| Fresh recording, same participant | Both rules labelled 11.30 s down. The one-eye rule resumed prediction about 0.07 s earlier around one blink. |
| Second participant, same model and recording under both rules | Down-labelled time increased from 4.20 to 5.73 s. Unavailable time decreased from 4.37 to 2.83 s. Both rules missed the confirmed 7–11 s upward gaze. |
| Threshold check on the second participant | At 5 degrees, the timeline recovered 1.20 of 4 s of upward gaze but labelled 2.60 of 3 s of confirmed lens-facing time as down. Retain 15 degrees as the reference setting. |

The intervals use participant-confirmed intent and sampled visual review. Coverage measures how often the app produced a direction. Broader accuracy evaluation requires independently labelled recordings. Recordings and personal session exports are excluded from this repository.

### December 21 update: upward gaze, downward gaze and blinks

The recorded-video reference uses ResNet18 ONNX, a 15-degree direction threshold and the opt-in one-eye policy with a 2.5 px minimum eyelid opening. The table reports durations on development recordings.

| Question | Result |
| --- | --- |
| Did upward gaze work across recordings? | On one confirmed 4 s hold, median calibrated pitch reached only +4.91 degrees and all frames read towards camera. On another recording, the timeline matched 11.37 of 12 s of confirmed upward gaze. |
| Did the sequence repeat for another participant? | Across two scheduled upward holds, 8.20 of 10 s matched the cue. Across all scheduled targets, 22.88 of 30 s matched. The participant independently confirmed the 17–20 s downward hold. |
| Did a lower eye-opening cutoff help? | During those 3 s, 2.0 px recovered 0.58 s of additional correct down gaze but introduced 1.39 s of incorrect towards-camera gaze. Keep 2.5 px as the demo reference. |
| Did the app report gaze during visibly closed eyes? | In six reviewed closures on a separate clip, both cutoffs reported 0.00 s of gaze across 3.00 s of clearly closed eyes. Broader blink validation remains pending. |

[Experiment measurements, scoring and replay command](docs/GAZE_EYE_CUTOFF_20261221.md)

### Next milestones

1. Validate the horizontal threshold trial on unseen participants and check false side glances during lens-facing holds. Compare genuine blinks with open-eye downward gaze before using eyelid state to filter gaze.
2. Run the same saved video and live workflow on **Raspberry Pi 5, 8 GB, 64-bit Raspberry Pi OS** once available. Agree acceptance criteria and measure latency, overall FPS, CPU use, RAM and sustained thermal behaviour. Consider Jetson Orin Nano if measured Pi performance falls short.
3. Evaluate INT8 with training-only calibration, validation-based configuration selection and a held-out FP32 comparison. Investigate FGI-Net as a separate lightweight candidate.
4. Complete RT-GENE preparation and train a separate gaze model on Kaggle. Expand the RT-BENE pilot with additional participants and separate threshold selection from final evaluation.

## Team-leader progress summary

| Area | Completed and verified | Current status / next work |
| --- | --- | --- |
| Desktop workflow | Webcam/saved-video analysis, local recording, interval timeline, SQLite sessions, playback, JSON/CSV export and separate human reviews | Implemented; full manual acceptance checklist remains open |
| Input alignment | Versioned crop profiles, shared training/inference geometry, coordinate checks and explicit legacy Columbia eye-crop selection | Implemented and regression tested; annotation vs MediaPipe landmark domain gap remains |
| MPIIFaceGaze preprocessing | ZIP/extracted input, rejection reports, subject-separated splits, completion marker and dataset fingerprint | **36,486 accepted images; completed** |
| Kaggle experiments | GazeNet baseline compared with ImageNet-initialized ResNet18; validation-only model selection | **Completed; ResNet18 selected** |
| Held-out MPII evaluation | 2,841 images from unseen test subjects; angular metrics and direction confusion matrix archived | **7.40 deg mean angular error**; project holdout, not official LOPO |
| Local integration | Verified result import, compact inference checkpoint, metadata-aware GUI loading and CPU inference | Completed; model weights unchanged during webcam fixes |
| CPU baseline / lightweight-model preparation | Same ResNet18 checkpoint and p13-p14 test images; fixed threads, warm-up, input hashes, three timing passes and OS peak RSS | **Completed on laptop CPU:** 24.77 ms model forward, 17.11 headless video FPS, 496.88 MiB video-process peak RSS; Pi and full live GUI timing pending |
| Calibration and timing | Selected recorded-video calibration, live calibration, angle diagnostics, buffered-frame timestamp fix | Implemented; regression tests pass |
| Eye visibility | Original conservative policy plus opt-in trained-model aperture policy | Experimental; improves coverage, with down-gaze/blink limitations |
| Fresh recording review | One 87.98-second recording, fixed settings, sampled visual review and confirmed participant intent | **93.61% post-calibration coverage**, not accuracy; second development recording deferred |
| Automated verification | Prior 67 checks plus four ONNX parity/error-handling checks | **71/71 passed on 10 December 2026** |
| ONNX FP32 conversion | All three frozen checkpoints exported; full test-set parity plus fresh separate-process CPU latency/RSS benchmarks | **All passed; zero direction disagreements.** ResNet18 forward 22.78 to 12.65 ms; MobileNet 7.59 to 1.04 ms; KD 7.25 to 1.01 ms. Laptop recorded-video GUI verified; live capture and Pi testing pending |
| MobileNetV3-Small supervised experiment | 3D unit-vector gaze head, explicit ImageNet initialization, checkpoint/inference support, Kaggle notebook, export and ZIP/expanded-backup restore | **Training and CPU comparison complete:** epoch 12 selected; 8.318-degree test error (+0.914 vs ResNet18), 8.24 ms forward, 33.48 headless FPS; KD comparison completed; ResNet18 retained |
| RT-GENE | Single-session adapter and collection-preparation notebook implemented; s012 checksum verified and 1,220 crops prepared | Full collection, split assembly, Kaggle training and evaluation **pending** |
| Final generalization study | Evaluation tooling exists | Untouched recordings, multiple people/conditions and fully labelled accuracy evaluation pending |

## CPU baseline for lightweight-model comparison

AMD Ryzen 7 5825U laptop, Windows, CPU FP32, batch 1, two PyTorch intra-op threads.
Three passes were measured; no weights or inference rules were changed.

| Measurement | ResNet18 baseline | Scope |
| --- | ---: | --- |
| Held-out mean angular error | 7.404 deg | Same 2,841 MPII images, p13-p14; original confusion matrix reproduced |
| Inference checkpoint size | 42.72 MiB | 11.18 million parameters; weights stay outside Git |
| Model forward mean / P95 | 24.77 / 32.03 ms | Warmed forward only; excludes face detection and preprocessing |
| Recorded-video processing FPS | 17.11 | Decode + resize + estimator + timeline; excludes GUI, capture, recording and initialization |
| Video benchmark peak process RSS | 496.88 MiB | Includes Python/runtime and benchmark overhead; not full GUI RAM |
| Post-calibration unavailable rate | 6.39% | Same development recording; availability is not accuracy |

Gaze forward accounts for 48.91% and face landmarks for 32.08% of measured video
processing time. Optimization must consider both. **No Raspberry Pi FPS, full live
GUI FPS or new webcam accuracy is claimed.** The subsequent MobileNet comparison below measures speed gains with worse angular accuracy.
[Detailed report](docs/CPU_BASELINE_20261205.md),
[reproduction commands](docs/CPU_BASELINE_PROTOCOL.md),
[comparison CSV](docs/results/cpu_baseline_20261205/baseline_summary.csv).

## MobileNetV3-Small: measured comparison

Same laptop, test subjects and input hashes; archived ResNet18 reference versus
the supervised MobileNet candidate. Three CPU timing passes per measurement.

| Metric | ResNet18 | MobileNetV3-Small |
| --- | ---: | ---: |
| Held-out mean angular error | 7.404 deg | 8.318 deg |
| Compact inference checkpoint | 44.79 MB | 6.22 MB |
| Warmed model forward | 24.77 ms | 8.24 ms |
| Headless recorded-video FPS | 17.11 | 33.48 |
| Video-process peak RSS | 496.88 MiB | 422.31 MiB |
| Post-calibration unavailable rate | 6.39% | 6.79% |

**Decision:** keep ResNet18 as reference; MobileNet has not preserved accuracy.
The separate KD experiment is complete; see the comparison below. Coverage is not accuracy; FPS excludes
GUI/live capture and is not Raspberry Pi evidence. Background load is uncontrolled.
[Detailed comparison](docs/MOBILENET_RESULTS_20261205.md) and
[metrics CSV](docs/results/mobilenet_20261205/cpu_comparison.csv).

## Knowledge distillation: completed experiment

Frozen ResNet18 teacher, fresh ImageNet MobileNet student, 75% label cosine + 25%
teacher-vector cosine. Validation selected epoch 12. Kaggle training and local
CPU benchmark are complete; **ResNet18 remains the reference**.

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

Archived timings use the same inputs/settings, with uncontrolled background load.
Small error improvement is mixed across subjects; coverage is not accuracy, and
FPS is headless saved-video processing, not live GUI or Raspberry Pi.
[Full results](docs/DISTILLATION_RESULTS_20261206.md),
[CSV](docs/results/distillation_20261206/three_model_comparison.csv),
[training guide](docs/DISTILLATION_KAGGLE.md).
ONNX FP32 parity and laptop forward benchmarks are complete. [Measured results](docs/ONNX_FP32_RESULTS_20261210.md).
Next: an INT8 experiment. FGI-Net,
expanded RT-BENE validation and actual Pi benchmarking remain pending. No further KD tuning on test results.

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

### Earlier 88-second development-video review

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

The subsequent RT-GENE preparation phase added 10 label/identity/archive/download checks and four backup-restore checks. Four CPU benchmark checks and four MobileNet checks plus three KD checks bring the suite to **67 passed on 5 December 2026**. [Latest verification](docs/verification_mobilenet_20261205.json). MobileNet checks use synthetic images to exercise training/resume, inference export and restore; they do not establish model accuracy. The real s012 preparation accepted 1,220/1,220 samples. The user's downloaded checkpoint contains completed s000, s001, s002 and s012 sessions; a dedicated [resume notebook](notebooks/RTGENE_Resume_Kaggle.ipynb) restores this snapshot. Full RT-GENE collection preparation is still incomplete; no gaze training was run in this phase. [RT-GENE preparation evidence](docs/results/rtgene_20261203/s012_preparation.json).

Remaining limitations:

- Narrow eyelids during actual down gaze can cause unavailable output; lowering the gate indiscriminately can admit unreliable estimates.
- Brief false down predictions appear after eye reopening; blink rejection/recovery is not validated across people.
- Current webcam evidence is development review of one participant. Fully annotated, multi-person five-direction accuracy and known-vector webcam angular error are not available.
- Calibration can drift with head/camera movement. Shared crop geometry does not eliminate dataset-to-camera domain differences.
- The default is still `conservative-v1` with a 15-degree threshold. Published experimental video results require the explicit settings above.
- Full live GUI FPS/RAM, Raspberry Pi measurements, manual application acceptance, target/person/object attribution and clinical validation remain pending or outside this milestone. The headless laptop CPU measurements above do not replace those checks.

## Lightweight-model experiment and dataset expansion

ResNet18 CPU benchmarking and the supervised MobileNetV3-Small experiment are complete.
The student is smaller and faster on this laptop but has higher held-out error;
it does not replace the ResNet18 reference. The separate knowledge-distillation experiment is complete; it did not close the accuracy gap. [Measured comparison](docs/MOBILENET_RESULTS_20261205.md),
[training notebook](notebooks/MPIIFaceGaze_MobileNet_Kaggle.ipynb). FGI-Net
review and INT8 remain planned. The RT-BENE pilot is experimental. ONNX FP32
conversion parity is complete for all three frozen models.
Accuracy, latency, availability and memory must be compared under the same input
and participant protocol. Actual Raspberry Pi hardware measurements remain pending.
See the [CPU benchmark protocol](docs/CPU_BASELINE_PROTOCOL.md).

### Separate RT-GENE experiment

**Decision:** preserve the current MPII checkpoint, metrics and experimental settings as a baseline; move forward without requiring another development video. One fresh recording was reviewed; the initially proposed second recording was deferred. This is a development milestone, not final acceptance.

| Sequence | Planned work | Completion evidence |
| --- | --- | --- |
| 1 | Obtain RT-GENE and inspect its annotations, subject IDs and image variants | Documented input inventory and dataset terms |
| 2 | Build a dedicated adapter; verify gaze signs, normalization, crop and inference compatibility | Sample label/crop checks and regression tests |
| 3 | Freeze subject-separated train/validation/test splits | Manifests and leakage checks; no random neighboring-frame split |
| 4 | Train a separate RT-GENE experiment **on Kaggle** | Configurations, environment, histories and validation-selected checkpoint |
| 5 | Evaluate on held-out RT-GENE data | Mean/median/P90 angular error and direction metrics with class support |
| 6 | Compare models on the same untouched recordings and CPU setup | Time-weighted direction agreement, unavailable rate, blink behavior and runtime |

The first RT-GENE session has now been checked and preprocessed. The dedicated adapter, archive manifest, repeat-participant checks and preparation-only Kaggle notebook are in place; full collection execution and split assembly are pending. See the [preparation guide](docs/RTGENE_PREPARATION.md). Do not combine MPII and RT-GENE before verifying their input/label contracts across sessions. Within-dataset scores from different protocols are not directly comparable; shared deployment tests will determine whether RT-GENE helps this application. A new dataset does not automatically fix eye-visibility gates or guarantee higher accuracy. **No RT-GENE gaze training or accuracy results are claimed yet.**

Official references: [RT-GENE repository](https://github.com/Tobias-Fischer/rt_gene), [RT-GENE dataset](https://zenodo.org/records/2529036), [MPIIFaceGaze archive](https://doi.org/10.18419/darus-3240). Gaze360 access remained pending at the last user update; it is not blocking this phase.

## Run and reproduce

For ONNX inference use the CPU Python environment with the application requirements, PyTorch/torchvision and the dependencies in `requirements-onnx.txt`. Launch `python main.py`, choose **Select trained model** and open the exported `model.onnx`. With a recording whose first four seconds are confirmed lens-facing, select **Auto**, **15 degrees** and recorded calibration **0–4 s**. Select the one-eye option only for its experimental comparison. Export JSON to inspect the runtime, settings and interval timeline. [Export and benchmark instructions](docs/ONNX_FP32_PROTOCOL.md)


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
| `scripts/benchmark_cpu.py`, `configs/cpu_baseline_v1.json` | Frozen model and recorded-video CPU timing protocol, input hashes and peak RSS |
| `scripts/mobilenet_experiment.py`, `scripts/package_mobilenet.py` | Validation selection/export, resumable artifacts and explicit code-only Kaggle packaging |
| `docs/MOBILENET_KAGGLE.md`, `notebooks/MPIIFaceGaze_MobileNet_Kaggle.ipynb` | Step-by-step supervised student experiment; same MPII split and archived ResNet18 reference |
| `docs/CPU_BASELINE_20261205.md`, `docs/results/cpu_baseline_20261205/` | Laptop CPU baseline, stage timings, comparison CSV and verification |
| `scripts/prepare_kaggle_data.py`, `scripts/package_training.py` | Resume-aware data preparation and code-only packaging |
| `scripts/import_kaggle_results.py`, `scripts/run_local_mpii.py` | Verified local checkpoint import and application launch |
| `configs/`, `notebooks/` | Split definitions, annotation template and Kaggle experiment |
| `docs/results/mpii_20261202/` | Configurations, training histories, dataset metrics and aggregate video reviews |
| `docs/MPII_MILESTONE_20261203.md` | Dated milestone, decisions and remaining work for progress tracking |
| `tests/` | Automated tests and manual acceptance checklist |

Datasets, checkpoints, source videos, raw session JSON, screenshots, sessions and credentials remain outside Git. Only source code, tests, aggregate metrics and documentation are intended for publication. Historical reports are dated snapshots; the latest local status is this README and the December 5 CPU baseline report. Local session storage is not encrypted by the application.
