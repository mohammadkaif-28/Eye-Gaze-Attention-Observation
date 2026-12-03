"""Synthetic contract/regression tests; no real training or webcam capture."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys
from zipfile import ZipFile
import cv2
import numpy as np
import torch
from gaze.preprocessing import crop_input, mpii_vector
from gaze.learning import GazeNet, Predictor, build_model, gaze_angles, vector_direction, load_checkpoint
from scripts.preprocess_mpiifacegaze import prepare, validate_splits, Source
from scripts.train import GazeDataset, check_disjoint, dataset_metadata, train


def fixture(folder):
    archive=folder/"Data.zip"
    points=[60,65,80,65,120,65,140,65,85,120,115,120]
    with ZipFile(archive,"w") as z:
        for n in range(3):
            p=f"p{n:02d}"
            image=np.random.default_rng(n).integers(0,255,(200,200,3),dtype=np.uint8)
            ok,raw=cv2.imencode(".jpg",image); assert ok
            z.writestr(f"Data/{p}/day01/0001.jpg",raw.tobytes())
            values=[100,100,*points,*([0]*6),0,0,600,0,-100,0,0]
            z.writestr(f"Data/{p}/{p}.txt","day01/0001.jpg "+" ".join(map(str,values))+"\n")
    split=folder/"splits.json"
    split.write_text(json.dumps(dict(train=["p00"],val=["p01"],test=["p02"])))
    return archive,split


class MPIITests(unittest.TestCase):
    def test_coordinate_signs(self):
        cases=[([0,0,0],"towards camera"),([200,0,0],"right"),([-200,0,0],"left"),
               ([0,-200,0],"up"),([0,200,0],"down")]
        for target,label in cases:
            v=mpii_vector([0,0,600],target)
            self.assertAlmostEqual(np.linalg.norm(v),1)
            self.assertEqual(vector_direction(v),label)
        self.assertGreater(gaze_angles(mpii_vector([0,0,600],[0,-100,0]))[1],0)
        with self.assertRaises(ValueError): mpii_vector([0,0,0],[0,0,0])

    def test_columbia_crop_matches_previous_script(self):
        frame=np.random.default_rng(42).integers(0,255,(300,400,3),dtype=np.uint8)
        x,y,w,h=35,24,200,230
        old=cv2.resize(frame[int(y+.22*h):int(y+.53*h),int(x+.06*w):int(x+.94*w)],(128,128),interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(old,crop_input(frame,"columbia-eye-v1",face_box=(x,y,w,h)))

    def test_preprocess_zip_and_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); archive,split=fixture(root); output=root/"out"
            report=prepare(archive,output,split)
            self.assertEqual(report["counts"],dict(train=1,val=1,test=1))
            self.assertEqual(dataset_metadata(output)["input_profile"],"landmarks6-face-v1")
            dataset=GazeDataset(output/"train.csv")
            self.assertEqual(dataset.rows[0]["subject"],"p00")
            expected=mpii_vector([0,0,600],[0,-100,0])
            np.testing.assert_allclose([float(dataset.rows[0][k]) for k in ("x","y","z")],expected)
            source=Source(archive)
            try:
                frame=cv2.imdecode(np.frombuffer(source.read("p00/day01/0001.jpg"),np.uint8),cv2.IMREAD_COLOR)
                direct=crop_input(frame,"landmarks6-face-v1",landmarks=np.array([[60,65],[80,65],[120,65],[140,65],[85,120],[115,120]]))
                _,encoded=cv2.imencode(".jpg",direct,[cv2.IMWRITE_JPEG_QUALITY,95])
                self.assertEqual((output/dataset.rows[0]["path"]).read_bytes(),encoded.tobytes())
                with self.assertRaises(ValueError): source.read("../escape.jpg")
            finally: source.close()
            check_disjoint(dataset,GazeDataset(output/"test.csv"))
            args=argparse.Namespace(epochs=1,batch_size=1,patience=2,threads=1,lr=.001,seed=42,
                device="cpu",data=str(output),output=str(root/"run"),resume=None)
            train(args)
            _,checkpoint=load_checkpoint(root/"run/best.pt")
            self.assertEqual(checkpoint["input_profile"],"landmarks6-face-v1")
            self.assertEqual(Predictor(root/"run/best.pt").input_profile,"landmarks6-face-v1")
            from scripts.evaluate import main as score_test
            with patch.object(sys,"argv",["evaluate.py","--data",str(output),"--checkpoint",str(root/"run/best.pt"),"--output",str(root/"metrics.json")]):
                score_test()
            metrics=json.loads((root/"metrics.json").read_text())
            self.assertEqual(metrics["samples"],1)
            self.assertEqual(np.array(metrics["confusion_matrix_true_rows_predicted_columns"]).sum(),1)
            args.resume=str(root/"run/last.pt"); args.epochs=2; args.lr=.002
            with self.assertRaisesRegex(ValueError,"Resume must preserve"): train(args)

    def test_subject_and_image_leakage(self):
        def row(subject,path,digest):
            return dict(subject=subject,path=path,source_sha256=digest,recording=path,identity=subject)
        a=SimpleNamespace(rows=[row("p00","a","hash1")])
        for b in [row("p00","b","hash2"),row("p01","b","hash1")]:
            with self.assertRaises(ValueError): check_disjoint(a,SimpleNamespace(rows=[b]))
        with self.assertRaises(ValueError): validate_splits(dict(train=["p00"],val=["p00"],test=["p01"]))

    def test_legacy_profile_is_explicit_and_calibration_is_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"model.pt"
            data=dict(architecture="gazenet-v1",coordinates="gaze360",model=GazeNet().state_dict())
            torch.save(data,path)
            with self.assertRaisesRegex(ValueError,"Legacy checkpoint"): Predictor(path)
            predictor=Predictor(path,input_profile="columbia-eye-v1")
            predictor.set_center([[1,2]]*10)
            np.testing.assert_equal(predictor.center,[1,2])
            with self.assertRaises(ValueError): predictor.set_center([[1,2]]*9)
            with self.assertRaises(ValueError): predictor.set_center([[1,2]]*10+[[50,2]])
            data["input_profile"]="landmarks6-face-v1";torch.save(data,path)
            with self.assertRaisesRegex(ValueError,"conflicts"): Predictor(path,input_profile="columbia-eye-v1")

    def test_resnet_output_without_network(self):
        torch.set_num_threads(1)
        model=build_model("resnet18-v1",pretrained=False).eval()
        with torch.inference_mode(): result=model(torch.zeros(1,3,128,128))
        self.assertEqual(tuple(result.shape),(1,3))
        self.assertAlmostEqual(float(result.norm()),1,places=5)

    def test_smoke_training_refused_and_completion_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); archive,split=fixture(root);output=root/"out"
            prepare(archive,output,split,limit_per_subject=1)
            args=argparse.Namespace(epochs=1,batch_size=1,patience=2,threads=1,lr=.001,seed=42,
                device="cpu",data=str(output),output=str(root/"run"),resume=None)
            with self.assertRaisesRegex(ValueError,"Smoke subset"): train(args)
            with self.assertRaisesRegex(ValueError,"completion marker"): dataset_metadata(root)


if __name__=="__main__": unittest.main()
