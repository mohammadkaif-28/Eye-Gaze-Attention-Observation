import csv
from pathlib import Path
import tempfile
import unittest
from scripts.evaluate_webcam import summarize_frames, load_intervals


class WebcamEvaluationTests(unittest.TestCase):
    def test_calibration_excluded_and_unavailable_preserved(self):
        rows=[dict(phase="calibration",expected="towards camera",predicted="up",seconds=3,processing_ms=5),
              dict(phase="test",expected="up",predicted="up",seconds=1,processing_ms=20,reason="valid"),
              dict(phase="test",expected="up",predicted="unavailable",seconds=2,processing_ms=30,reason="blur")]
        result=summarize_frames(rows)
        self.assertEqual(result["test_frames"],2)
        self.assertEqual(result["calibration_frames"],1)
        self.assertEqual(result["unavailable_frame_rate"],.5)
        self.assertAlmostEqual(result["unavailable_time_rate"],2/3)
        self.assertEqual(result["agreement_all_frames"],.5)
        self.assertEqual(result["cpu_processing_fps"],40)
        self.assertIsNone(result["mean_angular_error_deg"])

    def test_overlap_and_recalibration_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"labels.csv"
            path.write_text("start,end,phase,expected\n0,5,calibration,towards camera\n6,8,test,up\n",encoding="utf-8")
            self.assertEqual(len(load_intervals(path)),2)
            path.write_text("start,end,phase,expected\n0,5,test,up\n4,9,test,down\n",encoding="utf-8")
            with self.assertRaises(ValueError):load_intervals(path)
            path.write_text("start,end,phase,expected\n0,5,test,up\n6,11,calibration,towards camera\n",encoding="utf-8")
            with self.assertRaises(ValueError):load_intervals(path)

    def test_capture_gap_is_unavailable_time_not_an_extra_frame(self):
        rows=[dict(phase="test",expected="up",predicted="up",seconds=1,capture_gap_seconds=.9,
                   processing_ms=50,reason="valid")]
        result=summarize_frames(rows)
        self.assertEqual(result["test_frames"],1)
        self.assertEqual(result["unavailable_frame_rate"],0)
        self.assertAlmostEqual(result["unavailable_time_rate"],.9)
        self.assertAlmostEqual(result["capture_gap_seconds"],.9)


if __name__=="__main__":unittest.main()
