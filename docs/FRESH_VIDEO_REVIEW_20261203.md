# Fresh-video review and eye-visibility experiment

Reviewed on 3 December 2026. Source recording was made on 2 December at 22:55.
The supplied `observations5.json` is session `S-20261202-225734-67f9ef`.

## Frozen result before adapting the eye gate

The recording is **47.491 seconds / 1,421 frames**. The user used the previously
selected 10-degree direction threshold and a separate 0–5 second center interval.
A local replay reproduced every original interval exactly. Crop-boundary errors
were absent, and up was output continuously for 5.166 seconds. However, the
eye-opening check rejected 16.930 seconds; 0.400 seconds were unconfirmed changes.

After the actual frame-aligned calibration period (5.032 seconds), there were
42.459 observation seconds: 25.129 valid and 17.330 unavailable. **Coverage was
59.18%, not accuracy.** The user confirmed intended right at roughly 26–32 seconds
and intended left at 37–42 seconds. Intent is not proof of visibility or measured
3D gaze direction.

The measured eye widths were approximately 35–39 pixels, well above the 12-pixel
minimum. The blocking condition was opening/width <0.14. Representative median
ratios were about 0.108/0.090 during down, 0.131/0.107 during intended right and
0.033/0.027 during intended left. Thus, the left segment had much less visible
opening than the down/right segments.

Offline probes, explicitly bypassing quality checks for diagnosis only, produced
down/right on selected down/right frames. On the very-low-opening left samples,
the model instead produced down. Those probe outputs were never accepted as valid
session observations and were not used to claim accuracy.

## Implemented, opt-in experiment

The application now has two versioned eye-visibility policies. The original
`conservative-v1` remains the default and still exactly reproduces this frozen
export. `trained-aperture-v1-experimental` requires a trained image checkpoint.
It measures opening perpendicular to the eye-corner axis, requires at least
2.5 pixels and a 0.06 opening/width ratio, retains a 12-pixel eye-width minimum,
and removes heuristic iris-coordinate/agreement gates from this trained-image
path. Shared image quality, face, head pose, crop and frontal-domain checks remain.
Nearly closed eyes remain unavailable. Partial-opening estimates are capped at
0.65 tracking quality, which is not a calibrated probability of correctness.

These cutoffs were chosen after inspecting the development recording. They are
experimental and not a validated blink/occlusion detector. See
[policy definitions and launch instructions](EYE_VISIBILITY_EXPERIMENT.md).

## Measured comparison on the same recording

| Selected window | Reference | Original conservative output | Experimental output |
| --- | --- | --- | --- |
| 8–12 s | Visibly up | Up 4.00 s | Up 4.00 s |
| 14–18 s | Visibly down | Unavailable 4.00 s | Down 3.90 s; unavailable 0.10 s |
| 20–25 s | Center-like | Center 5.00 s | Center 5.00 s |
| 27–31 s | User-intended right | Unavailable 4.00 s | Right 3.60 s; down 0.17 s; unavailable 0.23 s |
| 33–37 s | Center-like | Center 4.00 s | Center 4.00 s |
| 38–42 s | User-intended left; very low eye opening | Unavailable 4.00 s | Unavailable 4.00 s |
| 43–47 s | Center-like | Center 4.00 s | Center 4.00 s |

| Observation-period measure, excluding calibration | Original | Experimental |
| --- | ---: | ---: |
| Valid estimate time | 25.129 s | 37.360 s |
| Unavailable time | 17.330 s | 5.099 s |
| Coverage | 59.18% | 87.99% |

The experiment recovers many down/right estimates. It does **not** establish
87.99% accuracy, resolve all right/down confusion, demonstrate reliable left
gaze on this clip, or establish generalization. Once used to develop the changed
gate, this recording is development data for that gate; the original frozen
result remains separately recorded.

## Verification and remaining work

- All **42 automated tests** passed, including partial/closed eyes, roll-invariant
  aperture, missing/multiple faces, blur, crop rejection, timeline and calibration.
- The original conservative replay exactly matches the supplied export.
- Duration totals and all selected-window comparisons reconcile.
- Headless GUI controls and policy metadata were checked without opening a camera.
- The checkpoint hash is unchanged; no real dataset training was run locally.

The next independent check must include visible left gaze, down and side gaze,
and deliberate closed-eye/blink negatives. Keep the candidate policy and 10-degree
threshold fixed. Eyes that are not sufficiently visible must remain unavailable.
Five-direction reliability, closed-eye rejection across people and other cameras,
and wider subject validation remain incomplete. Training, if subsequently needed,
continues on Kaggle.

The generated experimental report is local at
`runs/review_new_video_225734/experimental_observations.json`. It was not inserted
into the original session database. Aggregate evidence is in
[visibility_experiment_20261203.json](results/mpii_20261202/visibility_experiment_20261203.json).
No source video or participant frames are included in these repository reports.

## Subsequent fixed-settings recording

A separate 87.98-second recording was subsequently reviewed with unchanged settings: 93.61% post-calibration coverage, sustained visible left/right/up holds, a confirmed low-aperture down-gaze coverage failure and blink-reopening artifacts. See the [fresh review](FRESH_VIDEO_88SEC_20261203.md). The proposed second development recording was deferred; the MPII baseline is now frozen before RT-GENE. This does not change the original/experimental results above or establish generalization.
