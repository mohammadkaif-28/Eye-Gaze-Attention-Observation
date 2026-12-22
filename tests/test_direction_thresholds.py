import os
import tempfile
import unittest
from pathlib import Path

from gaze.learning import calibrated_direction, vector_direction
from gaze.vision import session_thresholds


class ThresholdTests(unittest.TestCase):
    def test_trial_preserves_vertical_and_changes_center_only(self):
        for yaw in range(-30, 31):
            for pitch in range(-30, 31):
                expected = calibrated_direction(yaw, pitch, 15)
                if expected == "towards camera" and abs(yaw) >= 10:
                    expected = "right" if yaw > 0 else "left"
                self.assertEqual(calibrated_direction(yaw, pitch, 10, 15), expected)

    def test_custom_and_raw(self):
        self.assertEqual(calibrated_direction(14, -10, 15, 10), "down")
        self.assertEqual(calibrated_direction(-10, 14, 10, 15), "left")
        self.assertEqual(calibrated_direction(10, 15, 10, 15), "up")
        self.assertEqual(vector_direction([-.21, 0, -1]), "towards camera")
        self.assertEqual(vector_direction([-.21, 0, -1], 10, 15), "right")
        self.assertEqual(vector_direction([0, .4, -1], 10, 15), "up")
        self.assertEqual(vector_direction([0, 0, 1], 10, 15), "indeterminate")
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                calibrated_direction(1, 2, 15, bad)

    def test_legacy_and_new_metadata(self):
        self.assertEqual(session_thresholds({"direction_threshold_deg": 12}), (12, 12))
        self.assertEqual(session_thresholds(dict(horizontal_threshold_deg=10,
            vertical_threshold_deg=15, direction_threshold_deg=None)), (10, 15))

    def test_window_controls(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from gaze.ui import W, Window
        app = W.QApplication.instance() or W.QApplication([])
        with tempfile.TemporaryDirectory() as root:
            window = Window(Path(root))
            try:
                def values():
                    return window.horizontal_threshold.value(), window.vertical_threshold.value()
                self.assertEqual(values(), (15, 15))
                window.checkpoint.clear()
                self.assertFalse(window.trial_button.isEnabled())
                window.checkpoint.setText("test.onnx")
                window.trial_button.click()
                self.assertEqual(values(), (10, 15))
                window.busy(True)
                self.assertFalse(window.vertical_threshold.isEnabled())
                self.assertFalse(window.baseline_button.isEnabled())
                window.busy(False)
                window.baseline_button.click()
                self.assertEqual(values(), (15, 15))
            finally:
                window.close()
