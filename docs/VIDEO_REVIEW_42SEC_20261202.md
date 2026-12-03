# Review of the supplied 42.62-second video and exported JSON

The original output misses visibly upward gaze and flickers between right and
center. Most of the sustained image-left segment is unavailable because the
required crop crosses the source-image boundary. A development replay with a
confirmed center reference and a 10-degree threshold improves the selected up
and right segments. Left remains unavailable. This is not a complete accuracy
evaluation or evidence of generalization to a new recording/person.

## Input verification

- Export: `observations45secvid.json`, session `S-20261202-220340-149017`.
- Actual video duration: **42.620544 seconds**; 1,273 decoded/processed frames.
- Original export has 56 time intervals; it is not a 56-frame recording.
- A fresh replay using the deployed checkpoint, no center calibration and the
  exported 15-degree threshold reproduced **all 56 intervals exactly**, including
  boundaries, labels, tracking states and reasons.
- Exported calibration reference is `null`.
- The user explicitly confirmed looking at the **camera lens during 0–4 seconds**.
  This interval was used only for calibration in the comparison.
- Detailed local audit and frame CSVs: `runs/review_42sec_220340/` (not committed).

## Original output

| Output | Duration |
| --- | ---: |
| Towards camera | 29.528 s |
| Right | 4.833 s |
| Left | 0.433 s |
| Up | 0.000 s |
| Down | 0.167 s |
| Unavailable | 7.661 s |

There are **34.960 seconds of valid estimates (82.03% coverage)**. Among that
valid time, 84.46% is labelled towards camera. Neither percentage is accuracy.
Unavailable time consists of 6.499 seconds of crop rejection and 1.162 seconds
of unconfirmed direction changes. The export contains no saved human reviews.
Tracking quality near 0.88 is not an 88% probability of gaze correctness.

## Timestamped visual review

The following are deliberately selected stable windows from sampled visual
inspection. They are exploratory visual labels, not measured 3D targets or
independently supplied annotations for every frame. Left/right use the image's
unmirrored directions. Exact lens fixation in later center-like windows is not
independently known.

| Window | Visible orientation | Original output in window | Center-calibrated, 10-degree diagnostic output |
| --- | --- | --- | --- |
| 0–4 s | Center; lens viewing confirmed by user | Center | Reserved for calibration, unscored |
| 6–10 s | Up | Center for all 4.000 s | Up for all 4.000 s |
| 12–15 s | Center-like | Center for all 3.000 s | Center for all 3.000 s |
| 18–24 s | Image-right | Right 3.367 s; center 1.933 s; unavailable 0.700 s | Right for all 6.000 s |
| 26–30 s | Center-like | Center for all 4.000 s | Center for all 4.000 s |
| 33–38 s | Image-left | Unavailable for all 5.000 s | Still unavailable for all 5.000 s |
| 40–42 s | Center-like | Center for all 2.000 s | Center for all 2.000 s |

No clear sustained down hold was identified in the sampled sequence. The brief
0.167-second `down` prediction does not establish down-gaze performance.

## Causes supported by the replay

**Up: center offset plus a decision boundary that is too high for the response
in this clip.** The confirmed center calibration produces yaw +0.0447 degrees,
pitch -6.5607 degrees. In the 6–10 second up window, median raw pitch is +7.8169
degrees, or approximately +14.3776 relative to center. This remains below 15.
Some frames briefly cross 15, but the existing dwell filter does not confirm
an up interval. Calibration alone at 15 degrees still outputs zero sustained up
time. The model is producing an upward response; the original direction rule
does not consistently turn it into an up label.

**Right: predictions straddle the threshold.** In the 18–24 second window, the
10th–90th percentile raw yaw range is 14.253–16.792 degrees, with median 15.313.
Small fluctuations around 15 produce right/center flicker and unconfirmed
transitions. The 10-degree counterfactual keeps this selected window right.

**Left: an input-crop rejection.** The portrait source is 576×1024; the application
preserves aspect ratio and processes it at 270×480. At approximately 34, 36 and
38 seconds the required crop starts at x=-4, -9 and -4 respectively. Its eye/mouth
landmarks may still be visible, but the required surrounding crop extends past
the image edge. Those frames never reach the gaze model. At approximately 32
seconds, while the crop still fits (x=0), the model does output left. Therefore
this clip does not justify treating all of the sustained left failure as incorrect
model predictions. Wider framing is the immediate controlled retest; silently
padding/clipping the existing input profile was not introduced.

## Comparison method and limits

The real pipeline was replayed at 15 degrees with the explicit 0–4 second
calibration interval, using `RecordedCalibration`. From its recorded raw angles,
the 10-degree counterfactual was computed with the same classifier, unchanged
quality gates and the same timeline dwell filter. Model weights, application
defaults and original session/export were not modified. The application supports
setting 10 degrees explicitly for a repeat of this development experiment.

The 10-degree setting was examined after seeing this recording's failures. The
same recording cannot establish an independent improvement in accuracy. Its down
coverage is also insufficient. No overall accuracy percentage is reported.
Calibration is included as unavailable time in the ordinary GUI session summary;
do not interpret that additional calibration time as new tracking failure.

## Repeat and next test

In the updated application, choose the existing MPII checkpoint and Auto input
profile, set Direction threshold to **10**, enable **Recorded video: use a known
center-only interval**, set Start **0** and End **4**, then analyse this video.
These settings reproduce the diagnostic condition; they are not a validated
universal preset.

For a fresh test, keep the candidate threshold fixed at 10 degrees and use wider
framing with space beside both sides of the face. Record an initial five-second
camera-lens center hold, then separate up/down/image-left/image-right/center holds
with transition gaps. Use only the initial hold for calibration. Verify visible
directions and timestamps before calculating per-direction recall, unavailable
rate or agreement. Change neither the threshold nor the model based on that
fresh test and then call the same recording an untouched test.

## Provenance

- Video SHA256: `e4a1ced45c80c44185716b9e400111078bade4c00e70c07185828c0737475916`
- Export SHA256: `9b3969bd04343f62a23b0cb8052961f7060aee04103a8a88ac960121e33ff2ae`
- Checkpoint SHA256: `97bd6ae6c1d66521a140f4798f56379bdd1fa5c93a3d2b3ced8c6087fa52dd19`

Participant frames and the source video are not included in this repository report.
