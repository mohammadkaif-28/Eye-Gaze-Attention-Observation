import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gaze.calibration import FivePointCalibration, DEFAULT_POINTS
from gaze.core import Observation, Timeline
from gaze.storage import Store

POINTS = dict(center=(3,-2), left=(-19,-7), right=(12,-5), up=(-5,10), down=(2,-23))


def frame(cal, seconds, xy, valid=True):
    fake = SimpleNamespace(last_diagnostics=dict(yaw_deg=xy[0], pitch_deg=xy[1]))
    phase = cal.before_frame(fake, seconds)
    return cal.observation(Observation("left","valid",.8) if valid else Observation(), phase)


def holds(cal, points=POINTS):
    for key,(a,b) in cal.windows.items():
        for t in range(int(a*10), int(b*10)):
            assert frame(cal, t/10, points[key]).status != "valid"


class FivePointTests(unittest.TestCase):
    def test_invalid_holds(self):
        for window in ((1,5), (6,7), (6,float("nan"))):
            with self.assertRaises(ValueError):
                FivePointCalibration(dict(DEFAULT_POINTS, left=window))
        for points in (dict(POINTS, right=(0,0)), dict(POINTS, up=(3,-1))):
            cal = FivePointCalibration(DEFAULT_POINTS)
            holds(cal, points)
            with self.assertRaises(ValueError):
                frame(cal, 25, (1,2))
        cal = FivePointCalibration(DEFAULT_POINTS)
        with self.assertRaises(ValueError):
            frame(cal, 25, (1,2))
        with self.assertRaises(ValueError):
            cal.finish(None, 22)

    def test_heldout_and_quality(self):
        cal = FivePointCalibration(DEFAULT_POINTS)
        holds(cal)
        self.assertEqual(frame(cal, 25, (-6,9)).direction, "up")
        before = json.dumps(cal.report())
        self.assertEqual(frame(cal, 26, (11,-6)).direction, "right")
        self.assertEqual(frame(cal, 27, (2,-2)).direction, "towards camera")
        self.assertEqual(frame(cal, 28, (11,-6), False).direction, "indeterminate")
        self.assertEqual(before, json.dumps(cal.report()))

    def test_export(self):
        cal = FivePointCalibration(DEFAULT_POINTS)
        holds(cal)
        timeline = Timeline()
        timeline.add(0,25,Observation(reason="unscored"))
        timeline.add(25,26,frame(cal,25,(12,-5)))
        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root)/"test.db")
            try:
                store.save("test",dict(five_point_calibration=cal.report(),
                           observation_starts_at_seconds=25),timeline.finish())
                path = Path(root)/"example.json"
                store.export("test",path)
                summary = json.loads(path.read_text())["post_calibration_summary"]
                self.assertEqual(summary["total_duration"],1)
                self.assertEqual(summary["directions"]["right"]["seconds"],1)
            finally:
                store.close()

    def test_gui_mode(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from gaze.ui import Window,W
        app = W.QApplication.instance() or W.QApplication([])
        with tempfile.TemporaryDirectory() as root:
            win = Window(Path(root))
            try:
                win.checkpoint.setText("test.onnx")
                win.video_calibration.click()
                win.five_mode.click()
                self.assertFalse(win.video_calibration.isChecked())
                self.assertFalse(win.horizontal_threshold.isEnabled())
                self.assertTrue(win.five_edit.isEnabled())
                self.assertFalse(win.camera_button.isEnabled())
                win.five_mode.click()
                self.assertTrue(win.camera_button.isEnabled())
                self.assertTrue(win.vertical_threshold.isEnabled())
            finally:
                win.close()

    def test_recorded_worker(self):
        from unittest.mock import patch
        from gaze.ui import Worker
        import numpy as np
        frame_image = np.zeros((16,16,3), dtype=np.uint8)
        frames = [(i/10,(i+1)/10,frame_image) for i in range(260)]
        with patch("gaze.ui.saved_frames",return_value=iter(frames)), patch("gaze.ui.Estimator") as model:
            estimator = model.return_value
            estimator.model_metadata.return_value = {}
            estimator.diagnostic_status.return_value = ""
            def infer(image, seconds):
                label = next((k for k,(a,b) in DEFAULT_POINTS.items() if a <= seconds < b), "up")
                x,y = POINTS[label]
                estimator.last_diagnostics = dict(yaw_deg=x,pitch_deg=y)
                return Observation("towards camera","valid",.9),image
            estimator.process.side_effect = infer
            worker = Worker(Path.cwd(), "example.mp4", "example.onnx", None, five_windows=DEFAULT_POINTS)
            results = []
            worker.result.connect(lambda *args:results.extend(args))
            worker.run()
            rows,meta,error = results
            self.assertFalse(error)
            self.assertFalse(meta["fixed_thresholds_active"])
            self.assertEqual(meta["observation_starts_at_seconds"],25)
            self.assertEqual([(r.start,r.direction) for r in rows if r.status=="valid"],[(25,"up")])

    def test_portrait_detail_preserves_pixels(self):
        import numpy as np
        from gaze.video import resize
        image = np.zeros((850,478,3), dtype=np.uint8)
        self.assertEqual(resize(image).shape[:2], (480,270))
        self.assertEqual(resize(image, portrait_detail=True).shape[:2], (720,405))
        self.assertIs(resize(image[:600], portrait_detail=True).base, image)
        landscape = np.zeros((720,1280,3), dtype=np.uint8)
        self.assertEqual(resize(landscape, portrait_detail=True).shape, resize(landscape).shape)

    def test_bad_hold_explains_missing_frames(self):
        cal = FivePointCalibration(DEFAULT_POINTS)
        for key,(a,b) in DEFAULT_POINTS.items():
            for t in range(a*10,b*10):
                if key == "down":
                    phase = cal.before_frame(None, t/10)
                    cal.observation(Observation(reason="neither eye meets minimum opening"), phase)
                else:
                    frame(cal, t/10, POINTS[key])
        with self.assertRaisesRegex(ValueError, "down.*0/40.*24.*neither eye"):
            frame(cal,25,(0,0))
