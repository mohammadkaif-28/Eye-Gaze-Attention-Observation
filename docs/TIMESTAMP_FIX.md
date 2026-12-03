# Webcam startup timestamp fix

The local error log showed `Timeline.add` rejecting an interval before the first
preview. The latest failed recordings each contained one frame at PTS 0. The
installed Python 3.12 environment reported `GetTickCount64()` for `time.monotonic`
with 15.625 ms resolution, while `perf_counter` reported `QueryPerformanceCounter()`
with 100 ns resolution. Reading buffered startup frames within the old clock tick
could therefore produce start=0/end=0 and also duplicate MPEG4 presentation times.

Capture now uses `perf_counter_ns`, subtracts the integer session origin, and maps
the result to millisecond timestamps matching the encoder. Frames arriving in the
same millisecond are coalesced by keeping the newest pending frame. Genuine stalls
still become unavailable time; the existing 100 ms observation limit is preserved.
Timeline validation remains strict and now includes the rejected timestamps in its
error message rather than silently accepting overlapping/zero-duration intervals.

Four regression cases failed on the previous implementation, including the observed
timeline exception and duplicate-PTS encoder failure. After the fix, five new timing
tests plus eight existing core/storage tests pass (13 total). Coverage includes the
GUI worker, actual MPEG4 encoding/decoding, buffered startup, duplicate timestamps,
positive intervals and preserving unavailable capture-gap time. Camera frames and
clock values were simulated; a live webcam retest remains required.

`scripts/run_local_mpii.py` now imports the application code beside the launcher.
`--app-root` still chooses the existing face asset and session-storage directory.
Close the running app and relaunch using the same command to activate the fix.
The original Desktop source files have not been modified by this update.

Google Clearcut HTTP 503 messages are separate log-upload failures. The traceback
for the shown dialog originates in the local timeline timestamp check. Dependency
versions, model weights and direction thresholds were not changed for this fix.
