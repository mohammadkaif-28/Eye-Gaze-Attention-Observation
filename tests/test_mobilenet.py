import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from gaze.learning import build_model, load_checkpoint, Predictor
from scripts.train import train, dataset_fingerprint
from scripts.mobilenet_experiment import select_and_export, backup, restore_run, validate_checkpoint


class MobileNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_pretrained_initialization_is_explicit(self):
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        with patch('gaze.learning.mobilenet_v3_small', return_value=mobilenet_v3_small(weights=None)) as builder:
            model=build_model('mobilenetv3-small-v1',pretrained=True)
            self.assertEqual(builder.call_args.kwargs['weights'],MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            self.assertEqual(model.backbone.classifier[-1].out_features,3)

    def test_subject_metrics_follow_manifest_order_and_reject_shuffle(self):
        from torch.utils.data import DataLoader, TensorDataset
        from scripts.evaluate import direction_metrics
        targets=torch.tensor([[0.,0.,-1.],[1.,0.,0.],[0.,0.,-1.]])
        predictions=torch.tensor([[0.,0.,-1.],[0.,0.,-1.],[0.,0.,-1.]])
        dataset=TensorDataset(predictions,targets)
        dataset.rows=[{'subject':'a'},{'subject':'b'},{'subject':'a'}]
        result=direction_metrics(torch.nn.Identity(),DataLoader(dataset,batch_size=2),torch.device('cpu'),15)
        self.assertEqual(result['per_subject']['a']['samples'],2)
        self.assertEqual(result['per_subject']['a']['mean_angular_error_deg'],0)
        self.assertEqual(result['per_subject']['b']['mean_angular_error_deg'],90)
        with self.assertRaisesRegex(ValueError,'unshuffled'):
            direction_metrics(torch.nn.Identity(),DataLoader(dataset,shuffle=True),torch.device('cpu'),15)

    def test_vector_gradient_and_checkpoint_roundtrip_without_network(self):
        model=build_model('mobilenetv3-small-v1')
        x=torch.randn(2,3,128,128)
        prediction=model(x)
        self.assertEqual(tuple(prediction.shape),(2,3))
        self.assertTrue(torch.allclose(prediction.norm(dim=1),torch.ones(2),atol=1e-5))
        (1+prediction[:,2]).mean().backward()
        self.assertTrue(torch.isfinite(model.backbone.classifier[-1].weight.grad).all())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            torch.save(dict(architecture='mobilenetv3-small-v1',coordinates='gaze360',
                            input_profile='landmarks6-face-v1',model=model.state_dict()),path)
            with patch('torch.hub.download_url_to_file',side_effect=AssertionError('Unexpected network')):
                restored,_=load_checkpoint(path)
                predictor=Predictor(path)
            model.eval();restored.eval()
            with torch.inference_mode(): self.assertTrue(torch.equal(model(x),restored(x)))
            frame=np.full((180,180,3),128,dtype=np.uint8)
            points=np.array([[60,60],[70,60],[100,60],[110,60],[70,110],[100,110]])
            direction,angles,crop=predictor.predict_frame(frame,landmarks=points)
            self.assertEqual(crop.shape,(128,128,3))
            self.assertTrue(np.isfinite(angles).all())

    def test_synthetic_train_resume_export_and_backup_restore(self):
        # Tiny artificial images exercise mechanics; no real MPII training/download.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); data=root/'data';data.mkdir()
            meta=dict(dataset='MPIIFaceGaze',coordinates='gaze360',input_profile='landmarks6-face-v1',image_size=128,smoke_test_only=True)
            (data/'dataset.json').write_text(json.dumps(meta))
            for s in ('train','val','test'):
                with (data/f'{s}.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=['path','x','y','z','subject','recording','identity'])
                    writer.writeheader()
                    for i in range(2):
                        name=f'{s}{i}.jpg'
                        Image.fromarray(np.random.default_rng(i).integers(0,255,(128,128,3),dtype=np.uint8)).save(data/name)
                        writer.writerow(dict(path=name,x=0,y=0,z=-1,subject=s,recording=s,identity=s))
            run=root/'run'; output=root/'results'
            args=argparse.Namespace(epochs=1,batch_size=2,lr=.0001,patience=5,seed=42,threads=1,workers=0,
                device='cpu',data=str(data),output=str(run),resume=None,architecture='mobilenetv3-small-v1',pretrained=False,allow_smoke=True)
            train(args)
            args.epochs=2;args.resume=str(run/'last.pt');train(args)
            cfg=dict(experiment='synthetic-test',architecture=args.architecture,input_profile=meta['input_profile'],
                     dataset_fingerprint=dataset_fingerprint(data),batch_size=2,lr=args.lr,seed=42,pretrained=False,
                     selection='validation only',baseline='baseline.json')
            baseline=dict(dataset_fingerprint=cfg['dataset_fingerprint'],selected=dict(mean_angular_error_deg=10.))
            (root/'baseline.json').write_text(json.dumps(baseline))
            baseline_dir=root/'docs/results/mpii_20261202';baseline_dir.mkdir(parents=True)
            (baseline_dir/'test_metrics.json').write_text(json.dumps(dict(mean_angular_error_deg=11.)))
            (root/'configs').mkdir();(root/'configs/mpii_mobilenet_v1.json').write_text(json.dumps(cfg))
            with patch('scripts.mobilenet_experiment.ROOT',root),patch('scripts.mobilenet_experiment.spec',return_value=cfg):
                report=select_and_export(run,output)
                self.assertTrue(report['export_probe_identical'])
                self.assertNotIn('test_comparison',report)
                old_hash=report['inference_checkpoint_sha256']
                self.assertEqual(select_and_export(run,output)['inference_checkpoint_sha256'],old_hash)
                archive=backup(run,output,data,root)
                target=root/'restored'
                self.assertGreater(restore_run(archive,target,target/'results'),0)
                self.assertEqual(restore_run(archive,target,target/'results'),0)
                expanded=root/'expanded'
                with zipfile.ZipFile(archive) as z: z.extractall(expanded)
                self.assertGreater(restore_run(expanded,root/'restored2',root/'results2'),0)
                (target/'last.pt').write_bytes(b'newer progress')
                with self.assertRaisesRegex(ValueError,'rollback'):
                    restore_run(archive,target,target/'results')
                _,checkpoint=load_checkpoint(run/'best.pt')
                checkpoint['dataset_fingerprint']='wrong'
                with self.assertRaises(ValueError): validate_checkpoint(checkpoint,cfg)


if __name__=='__main__': unittest.main()
