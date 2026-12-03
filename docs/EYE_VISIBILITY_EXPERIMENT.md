# Experimental eye visibility for the trained image model

The original estimator used the same eye-opening and iris-coordinate checks for
both the landmark heuristic and the trained face-image model. In the December 2
47.49-second recording, eye width was sufficient, but the 0.14 opening-ratio gate
prevented down/right frames from reaching the trained model. This is distinct
from the earlier portrait crop-boundary failure.

## Two explicit, recorded policies

| Policy | Rules | Intended use |
| --- | --- | --- |
| `conservative-v1` | Original width >=12 px, Euclidean opening/width >=0.14, iris-position and binocular-agreement checks | Default; reproduce archived sessions |
| `trained-aperture-v1-experimental` | Width >=12 px, perpendicular eyelid opening >=2.5 px and opening/width >=0.06; no heuristic iris-position/agreement gate | Opt-in experiment with a trained image checkpoint |

The new gate measures eyelid opening perpendicular to the eye-corner axis, so
horizontal landmark displacement cannot be counted as eye opening. It retains
the face-count, lighting/blur, glare, head-pose, crop-boundary and frontal-gaze
checks. Nearly closed eyes remain unavailable. Estimates with opening ratios
below the old 0.14 boundary have tracking quality capped at 0.65. That number is
a heuristic quality indicator, not prediction confidence.

The aperture cutoffs are provisional engineering choices informed by the reviewed
development recording. They are not a validated blink detector and cannot prove
that the iris is visible. The model still needs a separate test with independently
reviewed gaze directions, open eyes, deliberate closed-eye holds and blinks.

## Run the existing application with explicit experimental settings

Close the running application and use:

```powershell
cd "C:\Users\mdkai\Desktop\Eye-Gaze-Attention-Observation"
.\.venv\Scripts\python.exe "C:\workspace\eye-gaze-mpii-20261202\scripts\run_local_mpii.py" --app-root . --threshold 10 --eye-visibility trained-aperture-v1-experimental
```

For the supplied `22.55.00` recording, select the known center-only video interval
**0–5 seconds**, then analyse it. The model remains the same imported ResNet18.
The GUI includes an `Eyes: conservative` / `Eyes: experimental aperture` selector;
new session metadata records the policy and its numerical parameters. Live status
shows the measured aperture when landmarks are available. Selecting experimental
mode without a trained checkpoint is rejected.

For a CLI evaluation, `scripts/evaluate_webcam.py` accepts the same
`--eye-visibility` argument. Its existing separation of calibration and test
intervals still applies. Default invocations retain the conservative policy and
the original 15-degree threshold unless another threshold is explicitly supplied.

Changing an input-quality gate after reviewing a recording turns that recording
into development data for the changed gate. Preserve the original frozen result;
do not report the changed gate's performance on this recording as independent
validation. Raw images/videos, development frame CSVs and probe outputs remain
local under ignored `runs/` directories.
