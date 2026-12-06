"""Fresh-process orchestration for the fixed MPII output-vector KD experiment."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import mobilenet_experiment as shared


def spec():
    return json.loads((ROOT/'configs/mpii_distillation_v1.json').read_text())


def verify_teacher(cfg, metadata):
    import torch
    import torch._utils
    from gaze.distillation import load_teacher
    teacher = load_teacher(ROOT/cfg['teacher_file'], cfg['distillation']['teacher_sha256'],
                           cfg['dataset_fingerprint'], metadata, torch.device('cpu'))
    print('Frozen teacher verified:', cfg['distillation']['teacher_sha256'], flush=True)
    return teacher


def select_and_export(run, output, cfg=None):
    cfg = spec() if cfg is None else cfg
    summary = shared.select_and_export(run, output, cfg)
    supervised = json.loads((ROOT/cfg['supervised_baseline']).read_text())
    if supervised['dataset_fingerprint'] != cfg['dataset_fingerprint']:
        raise ValueError('Supervised student baseline has a different dataset')
    summary['distillation'] = cfg['distillation']
    summary['supervised_student_validation'] = supervised['student']
    summary['kd_minus_supervised_validation_deg'] = (summary['student']['mean_angular_error_deg'] -
                                                     supervised['student']['mean_angular_error_deg'])
    summary['interpretation'] = ('Fresh ImageNet student; fixed alpha, seed, split and hyperparameters. '
        'Compare with archived supervised MobileNet and ResNet18. Single seed; runtime versions may differ. '
        'Teacher only runs on training batches. Test is not used for selection.')
    if 'test_comparison' in summary:
        baseline_test = json.loads((ROOT/cfg['supervised_test']).read_text())
        test = json.loads((Path(output)/'test_metrics.json').read_text())
        if baseline_test['dataset_metadata'] != test['dataset_metadata'] or baseline_test['samples'] != test['samples']:
            raise ValueError('Supervised and KD test protocols differ')
        summary['test_comparison'].update(supervised_student_mean_deg=baseline_test['mean_angular_error_deg'],
            kd_minus_supervised_deg=test['mean_angular_error_deg']-baseline_test['mean_angular_error_deg'])
    (Path(output)/'comparison.json').write_text(json.dumps(summary, indent=2))
    return summary


def train_fixed(data, run, output, work, resume=False):
    import torch
    import torch._utils
    from scripts.train import train, dataset_metadata
    cfg = spec()
    if not torch.cuda.is_available():
        raise ValueError('Enable a Kaggle GPU for this real-data experiment')
    print('Verified:', shared.verify_data(data, cfg), flush=True)
    # Verify metadata/hash before creating a run. The actual training loads and freezes it again.
    teacher = verify_teacher(cfg, dataset_metadata(data))
    del teacher
    if resume:
        previous = torch.load(run/'last.pt', map_location='cpu', weights_only=True)
        shared.validate_checkpoint(previous, cfg)
        if not (run/'best.pt').is_file(): raise ValueError('Restore best.pt as well as last.pt')
        history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines() if line.strip()]
        if [h['epoch'] for h in history] != list(range(1, previous['epoch']+1)):
            raise ValueError('History and last.pt disagree; restore a complete backup before resuming')
        # Also checks best/history consistency and retains an existing export.
        from gaze.learning import load_checkpoint
        _, best = load_checkpoint(run/'best.pt')
        shared.validate_checkpoint(best, cfg)
        winner = min(history, key=lambda h: h['mean_angular_error_deg'])
        if winner['epoch'] != best['epoch'] or winner['mean_angular_error_deg'] != best['validation']['mean_angular_error_deg']:
            raise ValueError('best.pt and validation history disagree')
        if previous['epoch'] >= cfg['epochs'] or previous['stale'] >= cfg['patience']:
            print('Already stopped; checkpoints preserved. Continue to validation export.')
            print('BACKUP:', shared.backup(run, output, data, work, cfg))
            return
        if any(output.glob('*.pt')) or (output/'test_metrics.json').exists():
            raise ValueError('This run already has an inference export/test. Preserve it; do not resume training.')
    args = argparse.Namespace(data=str(data), output=str(run), architecture=cfg['architecture'],
        pretrained=True, device='cuda', resume=str(run/'last.pt') if resume else None,
        allow_smoke=False, teacher=str(ROOT/cfg['teacher_file']),
        teacher_sha256=cfg['distillation']['teacher_sha256'], kd_alpha=cfg['distillation']['alpha'],
        **{k:cfg[k] for k in ('epochs','batch_size','lr','patience','seed','threads','workers')})
    environment = dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(),
        code_manifest_sha256=shared.sha256(ROOT/'package_manifest.json') if (ROOT/'package_manifest.json').exists() else None)
    try:
        train(args)
    finally:
        if (run/'last.pt').is_file():
            with (run/'environment_history.jsonl').open('a') as stream:
                stream.write(json.dumps(environment)+'\n')
            try: print('BACKUP:', shared.backup(run, output, data, work, cfg), flush=True)
            except Exception as exc: print('Backup failed; preserve runtime files:', exc, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','restore','train','export','test','backup'))
    parser.add_argument('--work',type=Path,default=Path('/kaggle/working'))
    parser.add_argument('--input',type=Path,default=Path('/kaggle/input'))
    parser.add_argument('--source')
    parser.add_argument('--archive')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    work=args.work; data=work/'mpii_full'; run=work/'mpii_kd_run'; output=work/'mpii_kd_results'
    cfg=spec()
    if args.action=='backup':
        print('BACKUP:',shared.backup(run,output,data,work,cfg)); return
    if args.action=='restore':
        if not args.archive: raise ValueError('Supply --archive with the downloaded KD ZIP or expanded folder')
        print('Restored files:',shared.restore_run(args.archive,run,output,cfg)); return
    import torch
    import torch._utils
    torch.set_num_threads(cfg['threads'])
    if args.action=='prepare':
        from scripts.prepare_kaggle_data import prepare_local
        from scripts.train import dataset_metadata
        prepare_local(args.input,data,args.source)
        print('READY:',shared.verify_data(data,cfg),flush=True)
        verify_teacher(cfg,dataset_metadata(data))
    elif args.action=='train':
        train_fixed(data,run,output,work,args.resume)
    else:
        shared.verify_data(data,cfg)
        report=select_and_export(run,output,cfg)
        if args.action=='test':
            if not torch.cuda.is_available(): raise ValueError('Enable Kaggle GPU for test evaluation')
            path=output/'test_metrics.json'
            if path.exists(): print('Existing verified test report retained; no repeat scoring.')
            else:
                subprocess.run([sys.executable,'-u',str(ROOT/'scripts/evaluate.py'),'--data',str(data),
                    '--checkpoint',str(output/cfg['inference_name']),'--output',str(path),
                    '--device','cuda','--threshold',str(cfg['direction_threshold_deg'])],check=True)
            report=select_and_export(run,output,cfg)
            print('TEST METRICS:',path.read_text(),flush=True)
        print(json.dumps(report,indent=2),flush=True)
        print('BACKUP:',shared.backup(run,output,data,work,cfg),flush=True)


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: sys.exit('Stopped. Preserve/download the backup before ending the runtime.')
    except Exception as exc: sys.exit(f'Distillation step failed: {type(exc).__name__}: {exc}')
