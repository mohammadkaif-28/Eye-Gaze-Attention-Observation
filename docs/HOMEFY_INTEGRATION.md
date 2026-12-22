# Homefy integration for recorded video

## Reproduce the setup

Start in the eye-gaze repository with its active Python environment. Use a fresh sibling checkout for the commands below. Skip cloning and patching if the sibling already has the shared-face change. Do not reset a teammate's working tree.

```powershell
git clone https://github.com/Jayanth274/Homefy.git ../Homefy
git -C ../Homefy checkout --detach df9b9cb463cb77a8e9cde46372d074f801932f9a
$patch = (Resolve-Path ./docs/homefy-external-faces.patch).Path
git -C ../Homefy apply --check $patch
git -C ../Homefy apply $patch
python -m pip install -r requirements-training.txt -r requirements-onnx.txt pandas==3.1.1
python scripts/download_model.py
python main.py
```

The [compatibility patch](homefy-external-faces.patch) adds external face results to Homefy's FaceEngine. It retains the independent detector for standalone use and rejects multiple faces in shared mode. Homefy supplies its own hand model and reliability configuration. Use a trusted checkout. Without Homefy, leave the video checkbox off.

1. Confirm permission to process the recording. Select the private ResNet18 FP32 ONNX export with its accompanying metadata and automatic input profile.
2. Enable **Homefy (video)**. For the development settings use 15 degrees and the experimental one-eye option. Only select a calibration window if the person looks at the camera lens throughout it. We used 0-5 seconds and excluded those seconds from scoring.
3. Select **Analyse video**. Review intervals alongside eye states and facial events. **Export JSON** includes frame states and events under `metadata.homefy`. Keep session exports private. The optional **Load Homefy timeline** button supports previous aligned CSVs.

## Direction controls

Select a trained checkpoint to enable the horizontal (left/right) and vertical (up/down) controls. Both accept 0.10 to 45.00 degrees. **Baseline 15° / 15°** resets both values. The experimental button changes thresholds only. Enable lens calibration separately when a known interval is available.

Each axis qualifies when its absolute angle reaches its threshold. If both qualify, the larger absolute angle wins, with horizontal winning ties. With neither qualifying, the result is towards camera. Without calibration, the same rules apply to raw model angles. The landmark heuristic does not use degree thresholds.

JSON metadata stores `horizontal_threshold_deg` and `vertical_threshold_deg`. The legacy `direction_threshold_deg` is the common value for equal thresholds and null for unequal thresholds. Review and replay expand an older single value to both axes.

## Processing flow

```mermaid
flowchart TD
    A["Recorded frame and timestamp"] --> B["Shared face landmarks and pose"]
    B --> C["Gaze crop and ResNet18"]
    B --> D["Homefy measurements and reliability"]
    C --> E["Calibration and gaze intervals"]
    D --> F["Eye states and facial events"]
    E --> G["Session review and JSON"]
    F --> G
```

Homefy also uses the original image and its own hand detector. The two outputs share timestamps. A closed-eye label does not veto a gaze prediction.

For paired offline comparisons, run `python scripts/align_homefy_session.py GAZE_JSON HOMEFY_SESSION OUTPUT_CSV` on matching independent sessions, then `python scripts/shared_homefy.py GAZE_JSON OUTPUT_CSV SHARED_CSV`. Use new output paths. The second script times short independent and shared passes, checks timestamps and reports label disagreements.

## Development results, 22 December 2026

Two recordings contained 1,525 and 2,453 frames. Every decoded timestamp matched its Homefy frame. Combined estimator throughput was 15.84 and 18.99 FPS on the laptop CPU, excluding decoding, display and final export. These runs do not establish a speedup or Raspberry Pi performance.

With 15 degrees on both axes, lens calibration changed up-labelled duration from 0 to 4.37 seconds on recording A and 0 to 13.00 seconds on B. Homefy events remained unchanged. Each recording had 27 facial events across multiple categories.

The **Experimental 10° / 15°** button reproduces the offline trial. With center calibration enabled, reclassify calibrated center predictions with absolute yaw of at least 10 degrees as left or right by yaw sign before temporal filtering. Preserve existing up/down predictions, quality checks and the 15-degree vertical threshold.

| Recording and interval | Reference | Matching seconds at 15 degrees | Matching seconds in trial |
| --- | --- | ---: | ---: |
| A, 24-28 s | Right, visual review | 3.071 | 3.738 |
| B, 31-36 s | Right, confirmed | 0 | 4.967 |
| B, 50-56 s | Down, confirmed open eyes | 5.799 | 5.799 |
| B, 59-64 s | Down, confirmed open eyes | 5.000 | 5.000 |

Directions use the unmirrored viewer perspective. In B, unavailable time after the calibration window rose from 0.232 to 0.432 seconds. During the two confirmed down holds Homefy labelled both eyes closed for 5.14 and 5.00 seconds. Validate with separately labelled closed-eye intervals and new participants before changing defaults. These clips informed the trial and cannot establish independent accuracy.

## Five-point calibration for recorded video (experimental)

Choose a trained model, then enable **Five-point calibration (video, experimental)**.
Use **Set hold times...** to match the actual recording. This mode replaces center-only calibration and fixed direction thresholds. Webcam mode remains available after unchecking it. No weights are updated.

| Default seconds | Target |
| --- | --- |
| 0-5 | Camera lens |
| 6-10 | Left in the unmirrored image |
| 11-15 | Right in the unmirrored image |
| 16-20 | Up |
| 21-25 | Down |

Keep the head steady and use consistent targets. Leave gaps for transitions. A new recording can use 26-30 s center, 31-35 s up, 36-40 s right, 41-45 s down, 46-50 s left and 51-55 s center for testing. Log actual holds independently. Use a separate closed-eye interval. For a paired center-only replay, score exactly the same test windows.

Each target uses the median raw yaw and pitch of valid frames. After the latest hold, each valid angle pair is assigned to the nearest target by Euclidean distance in degrees before the existing dwell filter. Keep trajectories and targets consistent with calibration. Intermediate angles may be assigned to an unintended target. The prototype is session-specific.

The following trial safeguards are engineering choices awaiting validation. Holds must be non-overlapping and at least 2 seconds long, with at least 10 valid samples, 60% valid frames and 60% temporal span. The 80th percentile distance from the median must be at most 6 degrees. Targets must separate by at least 4 degrees, including signed displacement from center on the relevant axis. Invalid calibration stops scoring. Never use predicted test labels to adjust the hold windows.

JSON includes the windows, prototype angles and sample counts in metadata.five_point_calibration. Fixed settings are inactive. Use post_calibration_summary for test coverage. The original summary covers the complete timeline including unscored setup. Accuracy still requires independent target labels. Homefy events cover the entire video.

**Portrait detail (five-point video only).** This checkbox defaults on. It keeps up to 720 pixels of height for portrait videos, with a 640-pixel width cap and no upscaling. Turn it off to reproduce the original 480-pixel height limit. Landscape, webcam and center-only processing are unchanged. Pixel-based eye aperture and sharpness measurements can change with resolution. Compare results at the same resolution and check closed-eye intervals separately.

If calibration stops at the end of a hold, check the reported valid frame count, time span and main rejection reason. A green landmark overlay alone does not mean the eye is measurable. Verify timing and visibility before retrying. The report records the processing dimensions, resolution option and per-hold rejection counts.

## Blink and downward gaze experiment

Recorded Homefy sessions with a known center hold or five-point calibration automatically include a separate eye-state trial. Reopen a newly analysed session and look for **Eye-state trial after calibration** and **Experimental bilateral events**. JSON includes `metadata.homefy.eye_trial` and per-frame `eye_trial`. Original Homefy per-eye labels and gaze predictions remain independent. Never infer attention from these labels.

The trial normalizes each eye against its own median during a known open, lens-facing hold. It combines the six-point eye aspect ratio, perpendicular aperture divided by eye width and a geometric iris-overlap estimate (40/40/20). The last feature estimates overlap between landmarks, not actual iris visibility from pixels. It can be wrong during occlusion.

Both weighted ratios must be at most 0.18 for a closure. An average of at least 0.21 with both eyes at least 0.13 counts as open. Ambiguous measurements are uncertain. Missing or unreliable landmarks are unavailable. Setup frames are unscored. Closed runs under 60 ms are uncertain. A candidate blink requires an open state on either side of a 60-500 ms closed run. A sustained or incomplete closure stays separate. These are development heuristics, not calibrated probabilities.

Across a confirmed four-second open-eye downward hold, original Homefy labelled both eyes closed for 4.00 s. The trial estimated 3.78 s open, 0.15 s uncertain and 0.07 s closed, including one false blink candidate. On another recording of the same person, a separate 11 s of open downward holds changed from 10.14 s labelled closed to 11 s labelled open. These clips informed development. Blink precision and recall require independent frame-level labels including reopening. Keep the trial out of gaze gating.

### Separate RT-BENE pilot

Source: Cortacero, Fischer and Demiris (2019), [RT-BENE](https://zenodo.org/records/3685316), CC BY-NC-SA 4.0. Respect the noncommercial license. Keep downloads and model weights private.

Under `data/rtbene_pilot` place the official subject index and matching blink CSV and noglasses eye TAR files for s003, s007, s012 and s015. Run `python scripts/rtbene_pilot.py` from the project root. The script uses paired grayscale eye patches, excludes disagreement labels and trains a small two-channel CNN for eight epochs. This is our own CPU pilot, separate from the official pretrained models and the GUI. The s015 validation is a single-subject check, not full cross-validation. Metrics and weights are under `runs/rtbene_pilot`.

Pilot outcome: 5,997 training pairs and 1,810 validation pairs. On s015 there were 21 true blink labels detected, 8 missed, 359 false alarms and 1,422 correct open predictions. Blink precision 5.53%, recall 72.41%, F1 10.27%. Do not deploy this model. The next comparison needs additional participants and a separately selected decision threshold.
