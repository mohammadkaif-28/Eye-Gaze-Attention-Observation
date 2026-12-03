"""A user-identified calibration window, kept separate from scored video time."""
import math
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
