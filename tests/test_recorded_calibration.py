import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from gaze.calibration import RecordedCalibration
from gaze.core import Observation
from gaze.vision import Estimator


class FakeEstimator:
    def __init__(self, *args):
        self.predictor = SimpleNamespace(center=None)
        self.starts = 0

    def begin_calibration(self):
        self.starts += 1
        self.predictor.center = None

    def process(self, frame, start):
        if self.starts and start >= 5:
            self.predictor.center = np.array([1., -2.])
        return Observation("up", "valid", .8), frame

    def model_metadata(self):
        center = self.predictor.center
        return dict(center_yaw_pitch_deg=center.tolist() if center is not None else None)

    def diagnostic_status(self): return "test diagnostics"
    def close(self): pass


class RecordedCalibrationTests(unittest.TestCase):
    def test_entire_calibration_window_is_unscored_even_after_early_completion(self):
        c = RecordedCalibration(2, 7); e = FakeEstimator()
        obs = Observation("up", "valid", .8)
        self.assertNotEqual(c.observation(obs, c.before_frame(e, 0)).status, "valid")
        self.assertEqual(e.starts, 0)
        self.assertEqual(c.before_frame(e, 2), "calibration")
        e.predictor.center = np.array([1., -2.])
        self.assertNotEqual(c.observation(obs, c.before_frame(e, 6.9)).status, "valid")
        self.assertEqual(c.observation(obs, c.before_frame(e, 7)), obs)
        self.assertEqual(e.starts, 1)
        c.finish(e, 8)

    def test_failed_or_skipped_calibration_never_scores_later_frames(self):
        for first_time in (0, 8):
            c = RecordedCalibration(0, 5); e = FakeEstimator()
            if first_time == 0: c.before_frame(e, first_time)
            with self.assertRaisesRegex(ValueError, "did not complete"):
                c.before_frame(e, 8)

    def test_invalid_windows_and_short_recordings_are_rejected(self):
        for start, end in ((-1, 4), (1, 4), (float("nan"), 5), (0, float("inf"))):
            with self.assertRaises(ValueError): RecordedCalibration(start, end)
        c = RecordedCalibration(0, 5); e = FakeEstimator()
        c.before_frame(e, 0); e.predictor.center = np.array([0., 0.])
        with self.assertRaisesRegex(ValueError, "Recording ended"):
            c.finish(e, 4)

    def test_angles_and_vector_clear_after_face_disappears(self):
        e = Estimator.__new__(Estimator)
        e.last_ms = -1
        e.eye_visibility = "conservative-v1"
        e.predictor = SimpleNamespace(last_vector=np.array([1, 2, 3]), center=None)
        e.calibration_samples = None
        e.last_diagnostics = dict(yaw_deg=10., pitch_deg=20.)
        e.detector = SimpleNamespace(detect_for_video=lambda *_: SimpleNamespace(face_landmarks=[]))
        obs, _ = e.process(np.zeros((40, 40, 3), dtype=np.uint8), 0)
        self.assertEqual(obs.status, "face not detected")
        self.assertEqual(e.last_diagnostics, {})
        self.assertIsNone(e.predictor.last_vector)
        self.assertIn("no angle estimate", e.diagnostic_status())

    def test_gui_worker_applies_selected_video_window(self):
        from PySide6.QtCore import QCoreApplication
        from gaze.ui import Worker
        app = QCoreApplication.instance() or QCoreApplication([])
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker = Worker(root, str(root/"source.mp4"), "model.pt", root/"unused.mp4", calibration_window=(2, 7))
            results = []
            worker.result.connect(lambda *r: results.append(r))
            with patch("gaze.ui.Estimator", FakeEstimator), patch("gaze.ui.saved_frames", return_value=iter(
                    [(i/10, (i+1)/10, frame) for i in range(80)])):
                worker.run()
            intervals, metadata, error = results[0]
            self.assertEqual(error, "")
            self.assertEqual(metadata["recorded_center_calibration_interval"], [2., 7.])
            self.assertTrue(all(r.start >= 7 for r in intervals if r.status == "valid"))
            self.assertTrue(any(r.status == "valid" for r in intervals))


if __name__ == "__main__": unittest.main()
