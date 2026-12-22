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

For the offline trial only, reclassify calibrated center predictions with absolute yaw of at least 10 degrees as left or right by yaw sign before temporal filtering. Preserve existing up/down predictions, quality checks and the 15-degree vertical threshold.

| Recording and interval | Reference | Matching seconds at 15 degrees | Matching seconds in trial |
| --- | --- | ---: | ---: |
| A, 24-28 s | Right, visual review | 3.071 | 3.738 |
| B, 31-36 s | Right, confirmed | 0 | 4.967 |
| B, 50-56 s | Down, confirmed open eyes | 5.799 | 5.799 |
| B, 59-64 s | Down, confirmed open eyes | 5.000 | 5.000 |

Directions use the unmirrored viewer perspective. In B, unavailable time after the calibration window rose from 0.232 to 0.432 seconds. During the two confirmed down holds Homefy labelled both eyes closed for 5.14 and 5.00 seconds. Validate with separately labelled closed-eye intervals and new participants before changing defaults. These clips informed the trial and cannot establish independent accuracy.
