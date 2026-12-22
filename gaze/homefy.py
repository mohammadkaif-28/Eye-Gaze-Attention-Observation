"""Shared landmark adapter for the local Homefy checkout."""
import json
import sys
from pathlib import Path
import numpy as np

HOMEFY = Path(__file__).resolve().parents[2] / "Homefy"


class FacialSession:
    def __init__(self, homefy=HOMEFY, shared=True):
        for folder in (homefy, homefy.parent / "homefy-review-deps"):
            if folder.is_dir() and str(folder) not in sys.path:
                sys.path.append(str(folder))
        from engine import FaceEngine
        from face_lock import FaceLock
        from features import Temporal
        from reliability_model import load_model
        from events import eye_state, detect_events
        self.eye_state = eye_state
        self.detect_events = detect_events
        self.model, self.config = load_model(homefy / "models/reliability.json")
        self.temporal = Temporal()
        self.rows = []
        self.shared = shared
        if not (homefy / "models/hand_landmarker.task").is_file():
            raise FileNotFoundError("Homefy hand model missing")
        self.face = FaceEngine(hands=True, external_faces=True) if shared else FaceLock(hands=True)

    def close(self):
        if self.shared:
            self.face.hand.close()
        else:
            self.face.close()

    def process(self, original, start, end, result):
        from features import FEATURES, reliability_features
        index = len(self.rows)
        kwargs = {"face_result": result} if self.shared else {}
        row, pts = self.face.process(original, start * 1000, **kwargs)
        jitter = self.temporal.update(pts)
        if pts is not None and row["status"] != "not_observable":
            features = reliability_features(row, pts, original.shape[:2], jitter)
            score = float(self.model.predict_proba(np.array([[features[k] for k in FEATURES]]))[0])
            row["reliability_score"] = round(score, 3)
            if score < self.config["ok_threshold"]:
                row["status"] = "low_confidence"
                row["reasons"] = "|".join(filter(None, [row["reasons"], "model_score_low"]))
        row.update(frame=index, start_s=start, end_s=end)
        self.rows.append(row)
        return row["status"]

    def dataframe(self):
        import pandas as pd
        df = pd.DataFrame(self.rows)
        for key in ("right_eye_num", "left_eye_num"):
            df[key] = df.get(key, pd.Series(dtype=float)).round(4)
        df["right_eye"], df["left_eye"] = self.eye_state(df)
        return df

    def finish(self):
        df = self.dataframe()
        events = self.detect_events(df)
        columns = ["start_s", "end_s", "status", "reasons", "left_eye", "right_eye", "reliability_score"]
        frames = df.reindex(columns=columns)
        return {"frames": json.loads(frames.to_json(orient="records", double_precision=15)),
                "events": json.loads(events.to_json(orient="records"))}
