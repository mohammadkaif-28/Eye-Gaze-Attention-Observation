"""A user-identified calibration window, kept separate from scored video time."""
import math
from collections import Counter
from .core import Observation


class RecordedCalibration:
    def __init__(self, start, end):
        self.start, self.end = float(start), float(end)
        if not all(map(math.isfinite, (self.start, self.end))) or self.start < 0 or self.end-self.start < 4:
            raise ValueError("Choose a finite center-only video interval of at least 4 seconds, starting at or after 0")
        self.started = False
        self.validated = False

    def before_frame(self, estimator, seconds):
        if seconds < self.start:
            return "before calibration"
        if seconds >= self.end:
            self.validate(estimator)
            return "observation"
        if not self.started:
            estimator.begin_calibration()
            self.started = True
        return "calibration"

    def validate(self, estimator):
        if not self.started or estimator.predictor.center is None:
            raise ValueError("Center calibration did not complete in the selected video interval. Choose a stable lens-facing interval; no later frames were scored.")
        self.validated = True

    @staticmethod
    def observation(obs, phase):
        if phase == "before calibration":
            return Observation(reason="Before selected center calibration; unscored")
        if phase == "calibration":
            # Exclude the WHOLE selected interval, even if calibration finishes early.
            return Observation(reason="Selected center calibration interval; unscored: " + obs.reason)
        return obs

    def finish(self, estimator, last_end):
        if last_end is None or last_end <= self.end:
            raise ValueError("Recording ended before observations after the selected calibration interval")
        self.validate(estimator)


# Recorded-video only. Left and right refer to the unmirrored image.
DEFAULT_POINTS = {"center": (0, 5), "left": (6, 10), "right": (11, 15),
                  "up": (16, 20), "down": (21, 25)}


class FivePointCalibration:
    """Fit five robust 2D gaze prototypes, then freeze them for the remaining video."""
    def __init__(self, windows):
        if set(windows) != set(DEFAULT_POINTS):
            raise ValueError("Provide center, left, right, up and down holds.")
        self.windows = {}
        self.end = 0.
        for key, (start, end) in sorted(windows.items(), key=lambda item: item[1][0]):
            if not (math.isfinite(start) and math.isfinite(end) and
                    start >= self.end and end - start >= 2):
                raise ValueError(f"{key}: use non-overlapping holds of at least two seconds.")
            self.windows[key] = [float(start), float(end)]
            self.end = float(end)
        self.samples = {k: [] for k in windows}
        self.counts = dict.fromkeys(windows, 0)
        self.rejections = {k: Counter() for k in windows}
        self.points = {}
        self.first_scored = None

    def _fit(self):
        import numpy as np
        points = {}
        for key, samples in self.samples.items():
            start, end = self.windows[key]
            required = max(10, math.ceil(.6 * self.counts[key]))
            span = samples[-1][0] - samples[0][0] if samples else 0.
            if len(samples) < required or span < .6 * (end - start):
                reasons = self.rejections[key].most_common(1)
                cause = f" Most frequent issue: {reasons[0][0]} ({reasons[0][1]} frames)." if reasons else ""
                raise ValueError(
                    f"Insufficient tracking during {key} ({start:g}-{end:g} s). "
                    f"{len(samples)}/{self.counts[key]} valid frames (need {required}), "
                    f"span {span:.2f} s (need {.6 * (end-start):.2f} s).{cause} "
                    "Check hold times and use a clear, closer view of the eyes.")
            angles = np.asarray(samples)[:, 1:]
            point = np.median(angles, axis=0)
            if np.percentile(np.linalg.norm(angles - point, axis=1), 80) > 6:
                raise ValueError(f"Unstable {key} hold. Choose a steadier interval.")
            points[key] = point.tolist()
        x, y = points["center"]
        for key, gap in (("left", x-points["left"][0]), ("right", points["right"][0]-x),
                         ("up", points["up"][1]-y), ("down", y-points["down"][1])):
            if gap < 4:
                raise ValueError(f"Check {key} timing and direction. Need at least 4 degrees from center.")
        for key, point in points.items():
            if any(math.dist(point, other) < 4 for k, other in points.items() if k != key):
                raise ValueError(f"Overlapping gaze targets near {key}. Repeat calibration.")
        self.points = points

    def before_frame(self, estimator, seconds):
        self.estimator = estimator
        self.seconds = seconds
        if seconds >= self.end:
            if not self.points:
                self._fit()
                self.first_scored = seconds
            return "observation"
        return next((k for k, (a, b) in self.windows.items() if a <= seconds < b), "gap")

    def observation(self, obs, phase):
        from dataclasses import replace
        if phase in self.counts:
            self.counts[phase] += 1
            if obs.status != "valid":
                self.rejections[phase][obs.reason or obs.status] += 1
        if phase != "gap" and obs.status == "valid":
            diag = self.estimator.last_diagnostics
            pair = (diag["yaw_deg"], diag["pitch_deg"])
            if all(map(math.isfinite, pair)):
                if phase == "observation":
                    key = min(self.points, key=lambda k: math.dist(self.points[k], pair))
                    return replace(obs, direction="towards camera" if key == "center" else key,
                                   reason=obs.reason + " | five-point experimental")
                self.samples[phase].append((self.seconds, *pair))
            elif phase == "observation":
                return Observation(reason="Invalid gaze angles")
        if phase == "observation":
            return obs
        return Observation(reason=f"Five-point calibration: {phase} (unscored)")

    def finish(self, estimator, last_end):
        if self.first_scored is None:
            raise ValueError("Video must include testing after all five calibration holds.")

    def report(self):
        return dict(method="nearest-median-yaw-pitch-v1", windows_seconds=self.windows,
                    prototypes_deg=self.points, valid_samples={k: len(v) for k,v in self.samples.items()},
                    total_samples=self.counts, rejection_counts={k: dict(v) for k,v in self.rejections.items()},
                    first_scored_seconds=self.first_scored)
