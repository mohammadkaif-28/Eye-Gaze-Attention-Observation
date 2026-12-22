"""Align saved-video gaze intervals and Homefy frames using original video timestamps."""
import argparse
import csv
import json
from pathlib import Path

import av


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def video_times(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = None
        times = []
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Video frame has no timestamp")
            pts = float(frame.pts * frame.time_base)
            if origin is None:
                origin = pts
            start = pts - origin
            if times and start <= times[-1]:
                raise ValueError("Expected increasing video timestamps")
            times.append(start)
        return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gaze_json", type=Path)
    p.add_argument("homefy_session", type=Path)
    p.add_argument("output_csv", type=Path)
    args = p.parse_args()
    gaze = read_json(args.gaze_json)
    face = read_json(args.homefy_session / "ps_summary.json")
    source = Path(gaze["metadata"]["source"])
    if gaze["session_id"] != face["session_id"] or not source.samefile(face["source"]):
        raise ValueError("Provide the same session ID and same source file in both runs")
    if not gaze["metadata"].get("consent_confirmed") or gaze["metadata"].get("stopped_by_user"):
        raise ValueError("Use a completed consented saved-video session")
    with (args.homefy_session / "frames.csv").open(newline="", encoding="utf-8-sig") as file:
        facial = list(csv.DictReader(file))
    times = video_times(source)
    if not times or len(times) != len(facial) or len(times) != gaze["metadata"]["processed_frames"]:
        raise ValueError("Decoded video and both reports must cover the same frames")
    intervals = gaze["machine_observations"]
    rows = []
    pos = 0
    for index, (start, frame) in enumerate(zip(times, facial)):
        if int(frame["frame"]) != index:
            raise ValueError("Nonconsecutive Homefy frame index")
        while pos < len(intervals) and intervals[pos]["end_seconds"] <= start:
            pos += 1
        if pos == len(intervals) or start < intervals[pos]["start_seconds"]:
            raise ValueError(f"Gaze timeline does not cover frame {index}")
        obs = intervals[pos]
        end = times[index+1] if index+1 < len(times) else intervals[-1]["end_seconds"]
        rows.append([gaze["session_id"], index, start, end, frame["t_ms"], obs["direction_or_target"],
                     obs["quality_reason"], frame["status"], frame["reasons"], frame["eye_state_l"],
                     frame["eye_state_r"], frame["reliability_score"]])
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["session_id", "frame", "start_s", "end_s", "homefy_original_ms", "gaze_direction",
                         "gaze_reason", "face_status", "face_reasons", "left_eye", "right_eye", "face_score"])
        writer.writerows(rows)
    print(f"Aligned {len(rows)} frames: {args.output_csv}")


if __name__ == "__main__":
    main()
