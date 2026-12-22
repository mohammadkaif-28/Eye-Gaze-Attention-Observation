import unittest
from types import SimpleNamespace
from gaze.eye_state import classify_eye_states, eye_features


def run(ratios):
    frames, samples = [], []
    for i, value in enumerate([1]*20 + ratios):
        frames.append(dict(start_s=i/20, end_s=(i+1)/20, status="ok",
                           left_eye="closed", right_eye="open"))
        samples.append(None if value is None else [[.3*v,.3*v,.8*v] for v in value]
                       if isinstance(value,tuple) else [[.3*value,.3*value,.8*value]]*2)
    return frames, classify_eye_states(frames,samples,(0,1),1)


class EyeStateTests(unittest.TestCase):
    def test_open_down_and_blink(self):
        frames, trial = run([.28]*8 + [.08]*4 + [1]*5)
        self.assertEqual([f["eye_trial"] for f in frames[20:28]], ["open"]*8)
        self.assertEqual([e["type"] for e in trial["events"]], ["blink_candidate"])
        self.assertEqual(frames[0]["eye_trial"], "unscored")
        self.assertTrue(all(f["left_eye"]=="closed" for f in frames))
        self.assertEqual(trial["baseline_samples"],20)

    def test_missing_and_one_eye(self):
        frames, trial = run([(.04,.9),None,.1,1])
        self.assertEqual([f["eye_trial"] for f in frames[20:]],
                         ["uncertain","unavailable","uncertain","open"])
        self.assertFalse(trial["events"])

    def test_sustained_and_incomplete(self):
        for ratios in [[1]+[.03]*15+[1],[1]+[.05]*4,[None]+[.04]*3+[1]]:
            _,trial=run(ratios)
            self.assertEqual(trial["events"][0]["type"],"closure")

    def test_no_face_or_invalid_reference(self):
        self.assertIsNone(eye_features(SimpleNamespace(face_landmarks=[]),(480,640)))
        self.assertFalse(classify_eye_states([],[],(0,1),1)["available"])
        with self.assertRaises(ValueError):
            classify_eye_states([],[],(0,2),1)
        with self.assertRaises(ValueError):
            classify_eye_states([], [None], (0,1),1)
