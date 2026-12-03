# MPIIFaceGaze baseline milestone - 3 December 2026

## Outcome

Completed dedicated data preparation, two Kaggle training runs, validation-only selection, held-out dataset evaluation, verified CPU checkpoint integration, and local video diagnostics. The baseline is frozen for comparison; it has not passed comprehensive webcam acceptance. The next dataset is RT-GENE, with training on Kaggle.

## Measured progress

| Evidence | Result | Scope |
| --- | --- | --- |
| Accepted prepared images | 36,486 of 37,667 | 15 disjoint subjects; 1,181 documented rejections |
| Validation model comparison | 9.034 to 6.209 deg mean error | 31.28% reduction; same 3,665 validation images |
| Selected ResNet18 test | 7.404 / 6.916 / 12.887 deg mean / median / P90 | 2,841 images, project holdout; not official LOPO |
| Test direction rule | 65.72% at 15 deg | No up and only 5 right labels; not balanced five-direction validation |
| Original vs experimental eye gate | 59.18% to 87.99% coverage | Same inspected 47.49-second development recording |
| Fresh fixed-settings recording | 93.61% coverage | 87.98-second recording; sampled review, not overall accuracy |
| Automated checks | 42 passed | Implementation regression checks, not statistical model validation |

## Engineering changes delivered

- Shared crop contracts and explicit legacy checkpoint profiles; MPII label-axis mapping and input parity checks.
- Subject-separated manifests, image/identity leakage checks, dataset fingerprint and completion marker.
- Kaggle preparation resume, opt-in training/test cells, GazeNet/ResNet18 comparison and experiment artifacts.
- Selected-checkpoint hash/metadata verification and a compact inference export with unchanged model outputs on a CPU probe.
- High-resolution camera timing and buffered-frame coalescing, tested through encoding/decoding and the GUI worker.
- Explicit recorded calibration exclusion, failed-calibration guards, live calibration and raw/relative angle diagnostics.
- Versioned optional eye-aperture policy for the trained model, preserving the conservative default.
- Frame/time evaluation utilities, unavailable accounting and optional ground-truth-vector angular error.

## Open issues and decisions

1. Actual down gaze with narrow eyelids was unavailable for 3.50 of 4 seconds in the fresh recording. Keep this as a failure case.
2. Four short down predictions around blink reopening totalled 0.80 seconds. Blink recovery remains unresolved.
3. One participant and sampled reviews do not establish room-wide, multi-person or clinical reliability. Tracking quality and coverage are not accuracy.
4. Default policy/threshold remain conservative/15 degrees; development video results use experimental/10 degrees. Preserve both protocols.
5. The proposed second fresh development recording was deferred. Move to RT-GENE without claiming final acceptance.
6. RT-GENE adapter, subject splits, Kaggle training and evaluation are planned, not implemented. Keep datasets separate until input/label conventions are verified.
7. Compare candidate models on the same untouched recordings, with calibration separate from scored data; retain unavailable samples in the evaluation.

## Evidence index

- [Current README and progress matrix](../README.md)
- [Training and held-out reports](results/mpii_20261202/)
- [42-second diagnosis](VIDEO_REVIEW_42SEC_20261202.md)
- [47-second eye-visibility experiment](FRESH_VIDEO_REVIEW_20261203.md)
- [Fresh 88-second review and participant corrections](FRESH_VIDEO_88SEC_20261203.md)
- [Verification record](verification_20261203.json)

Published artifacts contain code, tests and aggregate evidence. Dataset images, model weights, raw observation exports and recordings remain local/private. The earlier `verification_20261202.json` records the pre-training implementation checkpoint; its pending-training items are superseded by this milestone.
