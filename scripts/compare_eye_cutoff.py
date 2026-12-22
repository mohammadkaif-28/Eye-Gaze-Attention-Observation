"""Compare the saved 2.5 px GUI baseline with an isolated 2.0 px replay."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaze import vision
from gaze.calibration import RecordedCalibration
from gaze.core import Timeline
from gaze.eye_visibility import ONE_EYE, rejection
from gaze.video import saved_frames, resize


def trial_rejection(metrics, policy):
    # Keep the original width and ratio checks. Only relax the absolute aperture test.
    if policy == ONE_EYE and 2.0 <= metrics["aperture_px"] < 2.5:
        metrics = dict(metrics, aperture_px=2.5)
    return rejection(metrics, policy)


def summarize(rows, start, end, label):
    durations = Counter()
    for row in rows:
        overlap = min(end, row["end_seconds"]) - max(start, row["start_seconds"])
        if overlap > 0:
            durations[row["direction_or_target"]] += overlap
    if abs(sum(durations.values()) - (end - start)) > 0.0001:
        raise ValueError("Label outside the fully covered timeline")
    result = dict(durations)
    if label in ("blink", "closed"):
        result["false_gaze_seconds"] = sum(v for k, v in durations.items() if k != "indeterminate")
    else:
        result["correct_seconds"] = durations[label]
    return {key: round(value, 4) for key, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--label", nargs=3, action="append", required=True, metavar=("START", "END", "LABEL"))
    args = parser.parse_args()
    baseline = json.loads(args.report.read_text(encoding="utf-8-sig"))
    m = baseline["metadata"]
    if not m["consent_confirmed"] or m["stopped_by_user"] or m["eye_visibility_policy"]["name"] != ONE_EYE:
        raise ValueError("Use a completed, consented one-eye baseline session.")
    if m.get("five_point_calibration"):
        raise ValueError("This cutoff comparison requires a center-only reference session.")
    calibration = RecordedCalibration(*m["recorded_center_calibration_interval"])
    labels = []
    for start, end, label in args.label:
        start, end = float(start), float(end)
        if label not in ("down", "up", "left", "right", "towards camera", "blink", "closed"):
            raise ValueError("Unknown label")
        if not (math.isfinite(end) and calibration.end <= start < end):
            raise ValueError("Use a finite interval after calibration")
        labels.append((start, end, label))
    horizontal, vertical = vision.session_thresholds(m)
    estimator = vision.Estimator(ROOT/"models/face_landmarker.task", m["checkpoint"],
                                 m["input_profile"], horizontal, ONE_EYE, vertical_threshold=vertical)
    timeline = Timeline()
    count = 0
    try:
        with patch.object(vision, "rejection", trial_rejection):
            for start, end, frame in saved_frames(m["source"]):
                phase = calibration.before_frame(estimator, start)
                observation, _ = estimator.process(resize(frame), start)
                timeline.add(start, end, calibration.observation(observation, phase))
                count += 1
        calibration.finish(estimator, timeline.last_end)
        if count != m["processed_frames"]:
            raise ValueError("Frame count differs from the saved baseline")
        print("Frames:", count, "baseline / trial center:", m["center_yaw_pitch_deg"], estimator.predictor.center)
    finally:
        estimator.close()
    trial = [interval.record("offline", i) for i, interval in enumerate(timeline.finish())]
    for start, end, label in labels:
        print(start, end, label)
        for cutoff, rows in [(2.5, baseline["machine_observations"]), (2.0, trial)]:
            print(cutoff, summarize(rows, start, end, label))


if __name__ == "__main__":
    main()
