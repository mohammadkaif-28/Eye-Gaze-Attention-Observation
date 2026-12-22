import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gaze.core import Observation
from gaze.ui import Worker


class CombinedVideoTest(unittest.TestCase):
    def test_shared_frames_and_independent_eye_labels(self):
        frame = np.zeros((12, 12, 3), dtype=np.uint8)
        samples = [(0., .2, frame), (.2, .4, frame)]
        landmarks = iter([object(), object()])
        seen = []
        with patch("gaze.ui.saved_frames", return_value=iter(samples)), \
             patch("gaze.ui.Estimator") as model, patch("gaze.ui.FacialSession") as adapter:
            estimator = model.return_value
            estimator.model_metadata.return_value = {}

            def predict(image, start):
                estimator.face_result = next(landmarks)
                seen.append(estimator.face_result)
                return Observation("down", "valid", .8), image

            estimator.process.side_effect = predict
            face = adapter.return_value
            face.finish.return_value = {
                "frames": [{"start_s": s, "end_s": e, "left_eye": "closed",
                            "right_eye": "closed"} for s, e, _ in samples],
                "events": [],
            }
            worker = Worker(Path.cwd(), "sample.mp4", None, None, combined=True)
            result = []
            worker.result.connect(lambda *args: result.extend(args))
            worker.run()
            rows, metadata, error = result
            self.assertEqual(error, "")
            self.assertTrue(model.call_args.kwargs["face_matrices"])
            self.assertEqual([call.args[1:] for call in face.process.call_args_list],
                             [(0., .2, seen[0]), (.2, .4, seen[1])])
            self.assertTrue(metadata["homefy"]["shared_landmarks"])
            self.assertEqual([row.direction for row in rows], ["down"])
            face.close.assert_called_once()
            estimator.close.assert_called_once()
