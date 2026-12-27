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
                self.assertTrue(win.auto_stable.isEnabled())
                self.assertFalse(win.auto_stable.isChecked())
                win.auto_stable.click()
                self.assertFalse(win.camera_button.isEnabled())
                win.five_mode.click()
                self.assertFalse(win.auto_stable.isEnabled())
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

    def test_transition_identifies_window_and_rejects_mixed_hold(self):
        cal = FivePointCalibration(DEFAULT_POINTS)
        for key, (a, b) in DEFAULT_POINTS.items():
            for t in range(a*10, b*10):
                target = "right" if key == "up" and t < 174 else key
                frame(cal, t/10, POINTS[target])
        with self.assertRaisesRegex(ValueError, r"Unstable up hold .*16-20 s.*Set hold times"):
            frame(cal, 25, POINTS["center"])
        self.assertFalse(cal.points)

    def test_failed_analysis_clears_old_selection(self):
        from unittest.mock import patch
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from gaze.ui import Window, W
        app = W.QApplication.instance() or W.QApplication([])
        with tempfile.TemporaryDirectory() as root:
            win = Window(Path(root))
            try:
                win.history.addItem("previous")
                win.session = "pending"
                with patch.object(win, "notify"):
                    win.completed([], {"source":"fresh.mp4"}, "Unstable up hold")
                self.assertIsNone(win.session)
                self.assertEqual(win.history.currentIndex(), -1)
                self.assertIn("fresh.mp4",win.summary.toPlainText())
                self.assertEqual(win.history.count(), 1)
            finally:
                win.close()


class StableHoldTests(unittest.TestCase):
    def prepare(self, missing=None, wrong=None):
        from gaze.calibration import StableFivePointCalibration
        cal = StableFivePointCalibration(DEFAULT_POINTS)
        eye = dict(width_px=40, aperture_px=8, aperture_ratio=.2)
        for key,(a,b) in DEFAULT_POINTS.items():
            for i in range(a*10,b*10):
                target = "right" if key == "up" and i < 175 else key
                if key == wrong:
                    target = "center"
                x,y = POINTS[target]
                blink = key == missing or i % 10 == 4
                eyes = [eye, dict(eye, aperture_px=0) if blink else eye]
                fake = SimpleNamespace(last_diagnostics=dict(yaw_deg=x,pitch_deg=y,eyes=eyes))
                phase = cal.before_frame(fake,i/10)
                obs = cal.observation(Observation("left","valid",.9),phase)
                self.assertEqual(obs.direction, "indeterminate")
        return cal

    def test_transition_blinks_and_separate_scoring(self):
        cal = self.prepare()
        self.assertEqual(frame(cal,25,POINTS["down"]).direction, "down")
        report = cal.report()
        # An excluded blink can sit at the edge of the search result.
        self.assertGreaterEqual(cal.samples["up"][0][0],17.5)
        for key, rows in cal.samples.items():
            a,b = report["windows_seconds"][key]
            self.assertAlmostEqual(b-a,2)
            for t,x,y in rows:
                self.assertTrue(a <= t < b)
                self.assertNotEqual(round(t*10) % 10,4)
                self.assertEqual((x,y), POINTS[key])
        self.assertEqual(report["search_windows_seconds"]["up"],[16,20])
        self.assertEqual(report["first_scored_seconds"],25)
        self.assertEqual(report["valid_samples"]["center"],18)
        self.assertEqual(report["total_samples"]["center"],20)
        self.assertEqual(report["prototypes_deg"]["up"],list(POINTS["up"]))
        before = json.dumps(report)
        frame(cal,26,POINTS["right"])
        self.assertEqual(json.dumps(cal.report()),before)

    def test_no_fallback_to_scored_frames(self):
        for cal in [self.prepare(missing="down"), self.prepare(wrong="down")]:
            with self.assertRaisesRegex(ValueError,"No stable down"):
                frame(cal,25,POINTS["down"])
            self.assertFalse(cal.points)
            self.assertIsNone(cal.first_scored)

    def test_sparse_tracking_rejected(self):
        cal = self.prepare()
        cal.frames["center"] = cal.frames["center"][:6]
        with self.assertRaisesRegex(ValueError,"No stable center"):
            frame(cal,25,POINTS["center"])

    def test_unstable_range_cannot_pass(self):
        cal = self.prepare()
        cal.frames["left"] = [(t, (-19 + 9*(-1)**i, -7), None)
                              for i,(t,_,_) in enumerate(cal.frames["left"])]
        with self.assertRaisesRegex(ValueError,"No stable left"):
            frame(cal,25,POINTS["left"])

    def test_last_search_range_kept_unscored(self):
        cal = self.prepare()
        self.assertIsNone(cal.first_scored)
        frame(cal,25.03,POINTS["center"])
        report = json.loads(json.dumps(cal.report()))
        self.assertLess(report["windows_seconds"]["down"][1],25)
        self.assertEqual(report["first_scored_seconds"],25.03)
        self.assertEqual(report["search_windows_seconds"]["down"],[21,25])
