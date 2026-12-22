"""Offline, paired Homefy and gaze replay with a single face landmarker."""
import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaze.calibration import RecordedCalibration, FivePointCalibration
from gaze.core import Timeline
from gaze.video import saved_frames, resize
from gaze.vision import Estimator, session_thresholds


def replay(meta, homefy, shared, limit=None):
    from gaze.homefy import FacialSession
    horizontal, vertical = session_thresholds(meta)
    window = meta.get("recorded_center_calibration_interval")
    calibration = RecordedCalibration(*window) if window else None
    if meta.get("five_point_calibration"):
        calibration = FivePointCalibration(meta["five_point_calibration"]["windows_seconds"])
    timeline = Timeline()
    with ExitStack() as stack:
        gaze = Estimator(ROOT / "models/face_landmarker.task", meta["checkpoint"],
                         meta["input_profile"], horizontal,
                         meta["eye_visibility_policy"]["name"], face_matrices=shared, vertical_threshold=vertical)
        stack.callback(gaze.close)
        facial = FacialSession(homefy, shared)
        stack.callback(facial.close)
        started = time.perf_counter()
        for index, (start, end, original) in enumerate(saved_frames(meta["source"])):
            if limit and index >= limit:
                break
            frame = resize(original, portrait_detail=meta.get("portrait_detail", False))
            if calibration:
                phase = calibration.before_frame(gaze, start)
            obs, _ = gaze.process(frame, start)
            if calibration:
                obs = calibration.observation(obs, phase)
            timeline.add(start, end, obs)
            facial.process(original, start, end, gaze.face_result)
        if not limit and calibration:
            calibration.finish(gaze, timeline.last_end)
        df = facial.dataframe()
        intervals = timeline.finish()
        indices = np.searchsorted([i.end for i in intervals], df.start_s, side="right")
        df["gaze_direction"] = [intervals[i].direction for i in indices]
        df["gaze_reason"] = [intervals[i].reason for i in indices]
        elapsed = time.perf_counter() - started
    return df.rename(columns={"status":"face_status", "reasons":"face_reasons",
                              "reliability_score":"face_score"}), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--homefy", type=Path, default=ROOT.parent / "Homefy")
    args = parser.parse_args()
    sys.path.insert(0, str(args.homefy.resolve()))
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    meta = report["metadata"]
    deps = args.homefy.resolve().parent / "homefy-review-deps"
    if deps.is_dir():
        sys.path.append(str(deps))
    import pandas as pd
    ref = pd.read_csv(args.reference)
    if not meta.get("consent_confirmed") or meta.get("stopped_by_user") or not ref.session_id.eq(report["session_id"]).all():
        raise ValueError("Provide matching completed and consented sessions")
    if args.output.exists():
        raise FileExistsError(args.output)
    for shared in (False, True):
        sample, elapsed = replay(meta, args.homefy, shared, limit=150)
        print("Shared" if shared else "Independent", len(sample), "frames", round(elapsed,3), "seconds", round(len(sample)/elapsed,2), "FPS", flush=True)
    df, elapsed = replay(meta, args.homefy, True)
    if len(df) != len(ref) or not np.allclose(df.start_s, ref.start_s, atol=1e-7, rtol=0):
        raise ValueError("Frame count or timestamps differ")
    df["session_id"] = report["session_id"]
    df["face_score"] = df.get("face_score", pd.Series(dtype=float)).round(3)
    print(len(df), "frames, full shared FPS", round(len(df)/elapsed,2))
    for key in ("gaze_direction", "face_status", "left_eye", "right_eye"):
        print(key, "disagreements", (df[key] != ref[key]).sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, mode="x", float_format=str)


if __name__ == "__main__":
    main()
