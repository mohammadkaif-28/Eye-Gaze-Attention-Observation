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
            spread = np.percentile(np.linalg.norm(angles - point, axis=1), 80)
            if spread > 6:
                raise ValueError(
                    f"Unstable {key} hold ({start:g}-{end:g} s). "
                    f"Angular spread {spread:.1f} degrees (80th percentile, limit 6). "
                    "Use Set hold times to select at least 2 steady seconds on that target. "
                    "Exclude transitions and check adjacent holds.")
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


class StableFivePointCalibration(FivePointCalibration):
    """Search only inside labelled setup holds. Never move the scoring boundary."""
    def __init__(self, windows):
        super().__init__(windows)
        self.search_windows = self.windows.copy()
        self.frames = {key: [] for key in windows}
        self.selection = {}

    def observation(self, obs, phase):
        if phase not in self.frames:
            return super().observation(obs, phase)
        from .eye_visibility import rejection, EXPERIMENTAL
        reason = None
        pair = None
        if obs.status != "valid":
            reason = obs.reason or obs.status
        else:
            diag = self.estimator.last_diagnostics
            eyes = diag.get("eyes", [])
            # Require both openings during fitting even in one-eye inference mode.
            if len(eyes) != 2 or any(rejection(eye, EXPERIMENTAL) for eye in eyes):
                reason = "blink or poor bilateral eye visibility"
            else:
                pair = (diag["yaw_deg"], diag["pitch_deg"])
                if not all(map(math.isfinite, pair)):
                    reason = "invalid angles"
                    pair = None
        self.frames[phase].append((self.seconds, pair, reason))
        return Observation(reason=f"Five-point calibration: {phase} (unscored)")

    def _select(self, key, center):
        import numpy as np
        from bisect import bisect_left
        start, end = self.search_windows[key]
        frames = self.frames[key]
        times = [f[0] for f in frames]
        best = None
        # Include the last possible start even for fractional hold times.
        starts = [start + i/10 for i in range(math.ceil((end-start-2)*10))]
        for a in starts + [end-2]:
            b = min(a+2, end)
            block = frames[bisect_left(times, a):bisect_left(times, b)]
            good = [(t,*xy) for t,xy,_ in block if xy is not None]
            required = max(10, math.ceil(.75*len(block)))
            if len(good) < required:
                continue
            data = np.asarray(good)
            angles = data[:,1:]
            median = np.median(angles, axis=0)
            distances = np.linalg.norm(angles-median, axis=1)
            spread = float(np.percentile(distances, 90))
            if spread > 6:
                continue
            kept = data[distances <= 6]
            if (len(kept) < required or kept[-1,0]-kept[0,0] < 1.6 or
                    np.diff(kept[:,0]).max() > .35):
                continue
            point = np.median(kept[:,1:], axis=0)
            if center is not None:
                dx,dy = point-center
                if dict(left=-dx, right=dx, up=dy, down=-dy)[key] < 4:
                    continue
            drift = np.linalg.norm(np.median(kept[:len(kept)//3,1:], axis=0) -
                                   np.median(kept[-(len(kept)//3):,1:], axis=0))
            if drift > 4:
                continue
            cost = spread + drift + 6*(1-len(kept)/len(block))
            if best is None or cost < best[0]:
                rejected = Counter(reason for _,_,reason in block if reason)
                if len(good) > len(kept):
                    rejected["angle outlier"] = len(good)-len(kept)
                best = (cost, [a,b], kept.tolist(), rejected, point,
                        dict(spread_p90_deg=spread, drift_deg=float(drift)))
        if best is None:
            valid = sum(xy is not None for _,xy,_ in frames)
            raise ValueError(f"No stable {key} hold in {start:g}-{end:g} s "
                             f"({valid}/{len(frames)} usable frames). Use Set hold times to include "
                             "2 steady seconds with both eyes visible. Check target direction.")
        _, window, samples, rejected, point, stats = best
        self.windows[key] = window
        self.samples[key] = samples
        self.rejections[key] = rejected
        self.counts[key] = len(samples) + sum(rejected.values())
        stats["search_frames"] = len(frames)
        stats["search_rejections"] = dict(Counter(r for _,_,r in frames if r))
        self.selection[key] = stats
        return point

    def _fit(self):
        center = self._select("center", None)
        for key in self.windows:
            if key != "center":
                self._select(key, center)
        super()._fit()
        self.frames.clear()

    def report(self):
        return dict(super().report(), selection_method="stable-two-second-v1",
                    search_windows_seconds=self.search_windows, selection=self.selection)
