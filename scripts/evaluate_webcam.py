"""Evaluate a frozen checkpoint on a separately annotated, consented webcam recording."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from gaze.video import saved_frames, resize
from gaze.vision import Estimator
from gaze.eye_visibility import POLICIES, CONSERVATIVE

LABELS=["left","right","up","down","towards camera"]


def load_intervals(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    previous=0.; seen_test=False; calibration_count=0
    for row in rows:
        row["start"]=float(row["start"]);row["end"]=float(row["end"])
        if not np.isfinite([row["start"],row["end"]]).all() or row["start"]<previous or row["end"]<=row["start"]:
            raise ValueError("Annotation intervals must be finite, ordered, non-overlapping and nonnegative")
        previous=row["end"]
        if row["phase"]=="calibration":
            calibration_count+=1
            if seen_test or calibration_count>1: raise ValueError("Use at most one calibration interval, before all test intervals")
            if row["end"]-row["start"]<4: raise ValueError("Allow at least four seconds for center calibration")
        elif row["phase"]=="test":
            seen_test=True
            if row["expected"] not in LABELS: raise ValueError("Unknown expected direction; use unmirrored image directions")
            has_vector=[bool(row.get(k,"")) for k in ("x","y","z")]
            if any(has_vector):
                if not all(has_vector): raise ValueError("Provide all three target-vector components or none")
                vector=np.array([float(row[k]) for k in ("x","y","z")])
                if not np.isfinite(vector).all() or abs(np.linalg.norm(vector)-1)>.01:
                    raise ValueError("Ground-truth gaze vectors must be finite unit vectors in project camera coordinates")
        else: raise ValueError("phase must be calibration or test; leave transition gaps unlabelled")
    if not seen_test: raise ValueError("At least one test interval required")
    return rows


def summarize_frames(rows):
    scored=[row for row in rows if row["phase"]=="test"]
    if not scored: raise ValueError("No scored test frames")
    matrix=np.zeros((5,6),dtype=int); durations=np.zeros((5,6))
    for row in scored:
        actual=LABELS.index(row["expected"])
        predicted=LABELS.index(row["predicted"]) if row["predicted"] in LABELS else 5
        gap=row.get("capture_gap_seconds",0.)
        matrix[actual,predicted]+=1;durations[actual,predicted]+=row["seconds"]-gap
        durations[actual,5]+=gap
    valid=int(matrix[:,:5].sum());total=int(matrix.sum());correct=int(np.trace(matrix[:,:5]))
    latency=np.array([row["processing_ms"] for row in scored])
    errors=[row["angular_error_deg"] for row in scored if row.get("angular_error_deg") is not None]
    per_class={}
    for i,name in enumerate(LABELS):
        support=int(matrix[i].sum()); predicted=int(matrix[:,i].sum())
        per_class[name]=dict(frames=support,recall_including_unavailable=float(matrix[i,i]/support) if support else None,
                            precision=float(matrix[i,i]/predicted) if predicted else None)
    return dict(test_frames=total,calibration_frames=sum(r["phase"]=="calibration" for r in rows),
        labels_true=LABELS,labels_predicted=LABELS+["unavailable"],confusion_matrix_frames=matrix.tolist(),
        confusion_matrix_seconds=durations.tolist(),per_class=per_class,
        unavailable_frame_rate=(total-valid)/total,
        unavailable_time_rate=float(durations[:,5].sum()/durations.sum()),
        capture_gap_seconds=sum(row.get("capture_gap_seconds",0.) for row in scored),
        agreement_all_frames=correct/total,agreement_available_frames=correct/valid if valid else None,
        cpu_processing_fps=1000*total/latency.sum(),latency_median_ms=float(np.median(latency)),
        latency_p90_ms=float(np.percentile(latency,90)),
        angular_samples=len(errors),mean_angular_error_deg=float(np.mean(errors)) if errors else None,
        angular_note="Raw camera-vector error only where independently measured target vectors are supplied; center-offset correction is for direction labels only.",
        unavailable_reasons=dict(Counter(r["reason"] for r in scored if r["predicted"]=="unavailable")),
        timing_note="CPU estimator throughput on saved frames, excluding decode/display; not live camera FPS.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True);p.add_argument("--annotations",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True,help="New report directory")
    p.add_argument("--face-model",default="models/face_landmarker.task")
    p.add_argument("--input-profile",choices=["columbia-eye-v1","legacy-face-v1"])
    p.add_argument("--threshold",type=float,default=15)
    p.add_argument("--eye-visibility",choices=POLICIES,default=CONSERVATIVE)
    p.add_argument("--label-source",required=True,choices=["independent-review","prompt-only"])
    args=p.parse_args(); intervals=load_intervals(args.annotations)
    output=Path(args.output)
    if output.exists(): raise ValueError("Choose a new output directory to preserve the previous report")
    torch.set_num_threads(2)
    estimator=Estimator(args.face_model,args.checkpoint,args.input_profile,args.threshold,args.eye_visibility)
    records=[];index=0;calibration_started=False;last_end=0.
    frames=saved_frames(args.video)
    try:
        for start,end,frame in frames:
            last_end=end
            while index<len(intervals) and start>=intervals[index]["end"]: index+=1
            if index>=len(intervals): break
            row=intervals[index]
            if start<row["start"]: continue
            if row["phase"]=="calibration" and not calibration_started:
                estimator.begin_calibration();calibration_started=True
            if row["phase"]=="test" and calibration_started and estimator.predictor.center is None:
                raise ValueError("Calibration did not finish before test; record a new trial with a stable center hold")
            tick=time.perf_counter();obs,_=estimator.process(resize(frame),start)
            elapsed=max((time.perf_counter()-tick)*1000,1e-6)
            angular=None
            if row["phase"]=="test" and row.get("x","") and obs.status=="valid":
                target=np.array([float(row[k]) for k in ("x","y","z")])
                pred=estimator.predictor.last_vector
                angular=math.degrees(math.acos(float(np.clip(np.dot(target/np.linalg.norm(target),pred/np.linalg.norm(pred)),-1,1))))
            duration=min(end,row["end"])-start
            records.append(dict(start=start,seconds=duration,capture_gap_seconds=max(0.,duration-.1),phase=row["phase"],
                expected=row["expected"],predicted=obs.direction if obs.status=="valid" else "unavailable",
                reason=obs.reason,processing_ms=elapsed,angular_error_deg=angular,
                **{key:estimator.last_diagnostics.get(key) for key in ("yaw_deg","pitch_deg","relative_yaw_deg","relative_pitch_deg")}))
        if last_end+.1<intervals[-1]["end"]: raise ValueError("Annotations extend beyond the recording")
        report=summarize_frames(records)
        report.update(estimator.model_metadata())
        report.update(label_source=args.label_source,
            interpretation="Agreement with prompts only; not verified accuracy" if args.label_source=="prompt-only" else "Agreement with independently reviewed direction labels",
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            annotations_sha256=hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest(),
            video_sha256=file_hash(args.video),protocol=intervals)
        output.mkdir(parents=True)
        (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        with (output/"frames.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        print(json.dumps(report,indent=2))
    finally:
        frames.close();estimator.close()


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


if __name__=="__main__":
    try: main()
    except Exception as exc: sys.exit(f"Webcam evaluation failed: {exc}")
