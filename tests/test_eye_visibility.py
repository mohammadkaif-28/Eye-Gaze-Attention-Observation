import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
import numpy as np
from gaze.eye_visibility import CONSERVATIVE, EXPERIMENTAL, eye_geometry, rejection
from gaze.vision import Estimator


def estimator_fixture(policy, aperture, bad_iris=False):
    # Project the generic head exactly; tests exercise gates, not gaze accuracy.
    model=np.array([(0,0,0),(0,330,65),(-225,-170,135),(225,-170,135),(-150,150,125),(150,150,125)],float)
    camera=np.array([[640,0,320],[0,640,240],[0,0,1]],float)
    projected,_=cv2.projectPoints(model,np.zeros(3),np.array([0.,0.,1000.]),camera,np.zeros(4))
    pts=np.tile([320.,240.],(478,1))
    pts[[1,152,33,263,61,291]]=projected.reshape(-1,2)
    pts[133]=pts[33]+[60,0];pts[362]=pts[263]-[60,0]
    for a,b,top,bottom,iris in [(33,133,159,145,468),(362,263,386,374,473)]:
        center=(pts[a]+pts[b])/2
        pts[top]=center-[0,aperture/2];pts[bottom]=center+[0,aperture/2]
        pts[iris]=center+[40 if bad_iris else 0,0]
    e=Estimator.__new__(Estimator);e.eye_visibility=policy;e.last_ms=-1
    e.haar=None;e.calibration_samples=None;e.calibration_start=e.calibration_last=None;e.last_diagnostics={}
    e.predictor=SimpleNamespace(center=np.array([0.,0.]),last_vector=None,
        predict_frame=Mock(return_value=('down',(0.,-20.),np.zeros((128,128,3),np.uint8))))
    e.detector=SimpleNamespace(detect_for_video=lambda *_:SimpleNamespace(face_landmarks=[
        [SimpleNamespace(x=p[0]/640,y=p[1]/480) for p in pts]]))
    frame=np.random.default_rng(7).integers(80,180,(480,640,3),dtype=np.uint8)
    return e,frame


class EyeVisibilityTests(unittest.TestCase):
    def test_open_and_closed_eyes(self):
        for gap in (0.,1.,1.5):
            m=eye_geometry([0,0],[36,0],[18,-gap/2],[18,gap/2])
            for policy in (CONSERVATIVE,EXPERIMENTAL):self.assertIsNotNone(rejection(m,policy))
        m=eye_geometry([0,0],[36,0],[18,-6],[18,6])
        for policy in (CONSERVATIVE,EXPERIMENTAL):self.assertIsNone(rejection(m,policy))

    def test_aperture_is_roll_invariant_and_excludes_horizontal_displacement(self):
        points=np.array([[0,0],[36,0],[15,-1],[21,1]],float)
        angle=.7;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        for p in (points,points@rotation.T):
            m=eye_geometry(*p)
            self.assertAlmostEqual(m['aperture_px'],2.)
            self.assertIsNotNone(rejection(m,EXPERIMENTAL))

    def test_small_and_invalid_inputs_remain_rejected(self):
        self.assertIsNotNone(rejection(eye_geometry([0,0],[11,0],[5,-3],[5,3]),EXPERIMENTAL))
        with self.assertRaises(ValueError):eye_geometry([0,0],[0,0],[1,1],[2,2])
        with self.assertRaises(ValueError):eye_geometry([np.nan,0],[36,0],[18,-6],[18,6])
        with self.assertRaisesRegex(ValueError,'requires a trained'):Estimator('unused',eye_visibility=EXPERIMENTAL)

    def test_partial_eye_reaches_trained_model_only_in_explicit_experiment(self):
        for policy in (CONSERVATIVE,EXPERIMENTAL):
            e,frame=estimator_fixture(policy,4.)
            obs,_=e.process(frame,0.)
            if policy==CONSERVATIVE:
                self.assertEqual(obs.status,'not observable');e.predictor.predict_frame.assert_not_called()
            else:
                self.assertEqual(obs.direction,'down');e.predictor.predict_frame.assert_called_once()
                self.assertLessEqual(obs.confidence,.65)
                self.assertIn('experimental',obs.reason)

    def test_nearly_closed_eye_never_reaches_predictor(self):
        e,frame=estimator_fixture(EXPERIMENTAL,1.)
        obs,_=e.process(frame,0.)
        self.assertEqual(obs.status,'not observable');e.predictor.predict_frame.assert_not_called()
        self.assertNotIn('yaw_deg',e.last_diagnostics)

    def test_model_path_does_not_require_heuristic_iris_offset(self):
        for policy in (CONSERVATIVE,EXPERIMENTAL):
            e,frame=estimator_fixture(policy,20.,bad_iris=True)
            obs,_=e.process(frame,0.)
            if policy==CONSERVATIVE:
                self.assertIn('iris geometry',obs.reason);e.predictor.predict_frame.assert_not_called()
            else:
                self.assertEqual(obs.direction,'down');e.predictor.predict_frame.assert_called_once()

    def test_blur_and_missing_faces_are_still_unavailable(self):
        e,frame=estimator_fixture(EXPERIMENTAL,4.)
        obs,_=e.process(np.full_like(frame,128),0.)
        self.assertEqual(obs.status,'low confidence');e.predictor.predict_frame.assert_not_called()
        for faces,reason in [([], 'face missing'),([[],[]], 'multiple faces')]:
            e,frame=estimator_fixture(EXPERIMENTAL,4.)
            e.detector=SimpleNamespace(detect_for_video=lambda *_, faces=faces:SimpleNamespace(face_landmarks=faces))
            obs,_=e.process(frame,0.)
            self.assertIn(reason,obs.reason);e.predictor.predict_frame.assert_not_called()

    def test_crop_failure_is_not_silently_accepted(self):
        e,frame=estimator_fixture(EXPERIMENTAL,4.)
        e.predictor.predict_frame.side_effect=ValueError('Model crop extends outside image; reframe participant')
        obs,_=e.process(frame,0.)
        self.assertEqual(obs.status,'not observable')
        self.assertIn('crop extends outside',obs.reason)


if __name__=='__main__':unittest.main()
