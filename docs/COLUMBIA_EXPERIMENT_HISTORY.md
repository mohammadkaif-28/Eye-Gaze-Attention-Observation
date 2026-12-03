# Columbia experiment history

Historical results retained from the pre-MPII README. These are separate experiments, not the current MPIIFaceGaze baseline. See the [current progress report](../README.md).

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
