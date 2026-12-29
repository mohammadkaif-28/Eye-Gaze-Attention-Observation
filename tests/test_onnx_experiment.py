import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scripts.onnx_experiment import assess_parity, vector_angles, fresh_directory, ROOT


class ONNXParityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT/'configs/onnx_fp32_v1.json').read_text())

    def test_identical_and_float_rounding_pass(self):
        reference = np.array([[.1,.2,-.97],[-.4,.1,-.91]], dtype=np.float32)
        reference /= np.linalg.norm(reference, axis=1, keepdims=True)
        candidate = reference.copy(); candidate[0,0] += 1e-7
        result = assess_parity(reference, candidate, reference, self.cfg)
        self.assertTrue(result['passed'])
        self.assertLess(result['max_prediction_angle_deg'], .001)

    def test_axis_sign_error_and_nonfinite_rejected(self):
        a = np.array([[.5,0,-np.sqrt(.75)]], dtype=np.float32)
        b = a.copy(); b[:,0] *= -1
        self.assertFalse(assess_parity(a,b,a,self.cfg)['passed'])
        self.assertAlmostEqual(float(vector_angles(a,b)[0]),60, places=4)
        with self.assertRaises(ValueError):
            assess_parity(a, np.full_like(a, np.nan), a, self.cfg)
        with self.assertRaises(ValueError):
            vector_angles(np.zeros((1,3)), a)

    def test_direction_boundary_disagreement_is_not_hidden(self):
        radians = np.radians([14.99999,15.00001])
        a = np.array([[-np.sin(radians[0]),0,-np.cos(radians[0])]])
        b = np.array([[-np.sin(radians[1]),0,-np.cos(radians[1])]])
        result = assess_parity(a,b,a,self.cfg)
        self.assertTrue(result['gates']['component_allclose'])
        self.assertFalse(result['gates']['direction_agreement'])
        self.assertFalse(result['passed'])

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = fresh_directory(Path(folder)/'run')
            (path/'evidence.json').write_text('{}')
            with self.assertRaises(ValueError):
                fresh_directory(path)
            self.assertTrue((path/'evidence.json').is_file())


if __name__ == '__main__':
    unittest.main()
