import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from gaze.distillation import gaze_distillation_loss, load_teacher, file_sha256
from scripts.train import train, dataset_fingerprint
from scripts import mobilenet_experiment as shared
from scripts import distillation_experiment as kd


class TinyGaze(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn=nn.BatchNorm1d(3)
        self.dropout=nn.Dropout(.2)
        self.head=nn.Linear(3,3)
        self.calls=0

    def forward(self,x):
        self.calls+=1
        x=x.mean((2,3))
        return nn.functional.normalize(self.head(self.dropout(self.bn(x))),dim=-1)


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def fixture(self,root):
        data=root/'data'; data.mkdir()
        metadata=dict(dataset='MPIIFaceGaze',coordinates='gaze360',input_profile='landmarks6-face-v1',image_size=128,smoke_test_only=True)
        (data/'dataset.json').write_text(json.dumps(metadata))
        for split in ('train','val','test'):
            with (data/f'{split}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['path','x','y','z','subject','recording','identity'])
                writer.writeheader()
                for i in range(2):
                    name=f'{split}{i}.jpg'
                    Image.fromarray(np.random.default_rng(i).integers(0,255,(128,128,3),dtype=np.uint8)).save(data/name)
                    writer.writerow(dict(path=name,x=0,y=0,z=-1,subject=split,recording=split,identity=split))
        fingerprint=dataset_fingerprint(data)
        teacher=root/'teacher.pt'
        torch.save(dict(architecture='resnet18-v1',coordinates='gaze360',model=TinyGaze().state_dict(),
            dataset_fingerprint=fingerprint,input_profile=metadata['input_profile'],dataset_metadata=metadata),teacher)
        return data,metadata,teacher

    def test_vector_loss_keeps_label_signal_and_detaches_teacher(self):
        pred=torch.tensor([[1.,0.,0.]],requires_grad=True)
        target=torch.tensor([[0.,1.,0.]])
        teacher=pred.detach().clone().requires_grad_()
        loss,gt,kd_loss=gaze_distillation_loss(pred,target,teacher,.25)
        self.assertEqual((loss.item(),gt.item(),kd_loss.item()),(.75,1.,0.))
        loss.backward()
        self.assertTrue(torch.equal(pred.grad,torch.tensor([[-.25,-.75,0.]])))
        self.assertIsNone(teacher.grad)
        with self.assertRaises(ValueError): gaze_distillation_loss(pred,target,teacher,1.)

    def test_teacher_is_frozen_rng_preserved_and_contract_checked(self):
        with tempfile.TemporaryDirectory() as tmp, patch('gaze.learning.build_model',side_effect=lambda *a,**k:TinyGaze()):
            root=Path(tmp); data,meta,path=self.fixture(root)
            fingerprint=dataset_fingerprint(data); digest=file_sha256(path)
            before=torch.get_rng_state().clone()
            model=load_teacher(path,digest,fingerprint,meta,torch.device('cpu'))
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            stats=model.bn.running_mean.clone()
            with torch.no_grad(): model(torch.rand(2,3,128,128))
            self.assertTrue(torch.equal(stats,model.bn.running_mean))
            with self.assertRaisesRegex(ValueError,'SHA256'): load_teacher(path,'wrong',fingerprint,meta,'cpu')
            with self.assertRaisesRegex(ValueError,'contract'): load_teacher(path,digest,'wrong',meta,'cpu')

    def test_resume_matches_uninterrupted_and_export_restore_retains_kd(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch('gaze.learning.build_model',side_effect=lambda *a,**k:TinyGaze()), \
                patch('scripts.train.build_model',side_effect=lambda *a,**k:TinyGaze()):
            root=Path(tmp); data,meta,teacher_path=self.fixture(root)
            digest=file_sha256(teacher_path)
            args=argparse.Namespace(data=str(data),output=str(root/'whole'),epochs=2,batch_size=2,lr=.0001,
                patience=5,seed=42,threads=1,workers=0,architecture='mobilenetv3-small-v1',pretrained=False,
                device='cpu',resume=None,allow_smoke=True,teacher=str(teacher_path),teacher_sha256=digest,kd_alpha=.25)
            teachers=[]
            def tracked(*a,**k):
                result=load_teacher(*a,**k);teachers.append(result);return result
            with patch('gaze.distillation.load_teacher',side_effect=tracked):
                train(args)
                args.output=str(root/'resumed');args.epochs=1;train(args)
                args.epochs=2;args.resume=str(root/'resumed/last.pt');train(args)
            whole=torch.load(root/'whole/last.pt',weights_only=True)
            resumed=torch.load(root/'resumed/last.pt',weights_only=True)
            for key in whole['model']: self.assertTrue(torch.equal(whole['model'][key],resumed['model'][key]),key)
            self.assertEqual([t.calls for t in teachers],[2,1,1])  # train only, never validation/test
            for teacher in teachers:
                self.assertFalse(teacher.training)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                self.assertTrue(torch.equal(teacher.bn.running_mean,torch.zeros(3)))
            cfg=dict(experiment='synthetic-kd',architecture=args.architecture,input_profile=meta['input_profile'],
                dataset_fingerprint=dataset_fingerprint(data),batch_size=2,lr=args.lr,seed=42,pretrained=False,
                selection='validation only',baseline='baseline.json',distillation=resumed['distillation'],
                inference_name='student_kd.pt',backup_name='kd-results.zip',config_file='kd.json',
                supervised_baseline='supervised.json',supervised_test='supervised_test.json')
            (root/'kd.json').write_text(json.dumps(cfg))
            baseline=dict(dataset_fingerprint=cfg['dataset_fingerprint'],selected=dict(mean_angular_error_deg=10.))
            (root/'baseline.json').write_text(json.dumps(baseline))
            (root/'supervised.json').write_text(json.dumps(dict(dataset_fingerprint=cfg['dataset_fingerprint'],student=dict(mean_angular_error_deg=12.))))
            baseline_dir=root/'docs/results/mpii_20261202';baseline_dir.mkdir(parents=True)
            (baseline_dir/'test_metrics.json').write_text(json.dumps(dict(mean_angular_error_deg=11.)))
            output=root/'results'
            with patch.object(shared,'ROOT',root),patch.object(kd,'ROOT',root):
                report=kd.select_and_export(root/'resumed',output,cfg)
                self.assertTrue(report['export_probe_identical'])
                self.assertIn('kd_minus_supervised_validation_deg',report)
                compact=torch.load(output/'student_kd.pt',weights_only=True)
                self.assertEqual(compact['distillation'],resumed['distillation'])
                self.assertNotIn('optimizer',compact)
                self.assertEqual(set(compact['model']),set(resumed['model']))
                old_hash=file_sha256(output/'student_kd.pt')
                kd.select_and_export(root/'resumed',output,cfg)
                self.assertEqual(old_hash,file_sha256(output/'student_kd.pt'))
                archive=shared.backup(root/'resumed',output,data,root,cfg)
                self.assertGreater(shared.restore_run(archive,root/'restored',root/'restored_results',cfg),0)
                self.assertEqual(shared.restore_run(archive,root/'restored',root/'restored_results',cfg),0)
                with self.assertRaisesRegex(ValueError,'Wrong experiment'):
                    shared.restore_run(archive,root/'other',root/'other_results',dict(cfg,experiment='supervised'))
            args.epochs=3;args.kd_alpha=.5
            with self.assertRaisesRegex(ValueError,'distillation'): train(args)
            args.kd_alpha=.25;args.teacher_sha256='wrong'
            with self.assertRaisesRegex(ValueError,'distillation'): train(args)


if __name__=='__main__': unittest.main()
