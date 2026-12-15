"""Helpers for the opt-in Kaggle supervised MobileNet experiment (no training on import)."""
import hashlib
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def spec():
    return json.loads((ROOT / 'configs/mpii_mobilenet_v1.json').read_text())


def verify_data(root, cfg=None):
    from scripts.train import GazeDataset, check_disjoint, dataset_fingerprint, dataset_metadata
    cfg = spec() if cfg is None else cfg
    meta = dataset_metadata(root)
    if meta.get('smoke_test_only') or meta['input_profile'] != cfg['input_profile']:
        raise ValueError('Full MPII data with the frozen crop profile required')
    if dataset_fingerprint(root) != cfg['dataset_fingerprint']:
        raise ValueError('MPII fingerprint differs from the original ResNet18 experiment')
    sets = {s: GazeDataset(Path(root) / f'{s}.csv') for s in cfg['counts']}
    counts = {s: len(d) for s, d in sets.items()}
    if counts != cfg['counts']:
        raise ValueError(f'Unexpected counts: {counts}')
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        check_disjoint(sets[a], sets[b])
    return counts


def validate_checkpoint(data, cfg):
    settings = {k: cfg[k] for k in ('batch_size', 'lr', 'seed', 'pretrained')}
    if (data.get('architecture') != cfg['architecture'] or
            data.get('dataset_fingerprint') != cfg['dataset_fingerprint'] or
            data.get('input_profile') != cfg['input_profile'] or
            data.get('training_settings') != settings or
            data.get('distillation') != cfg.get('distillation')):
        raise ValueError('Checkpoint differs from the frozen MobileNet experiment')


def select_and_export(run, output, cfg=None):
    """Use the training script's validation-selected best checkpoint; never use test."""
    import torch
    from gaze.learning import load_checkpoint
    cfg = spec() if cfg is None else cfg
    run, output = Path(run), Path(output)
    model, data = load_checkpoint(run / 'best.pt')
    validate_checkpoint(data, cfg)
    history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines() if line.strip()]
    best = min(history, key=lambda row: row['mean_angular_error_deg'])
    if best['epoch'] != data['epoch'] or best['mean_angular_error_deg'] != data['validation']['mean_angular_error_deg']:
        raise ValueError('best.pt and validation history disagree')
    baseline = json.loads((ROOT / cfg['baseline']).read_text())
    if baseline['dataset_fingerprint'] != cfg['dataset_fingerprint']:
        raise ValueError('Baseline dataset differs')
    baseline_test = json.loads((ROOT / 'docs/results/mpii_20261202/test_metrics.json').read_text())
    summary = dict(experiment=cfg['experiment'], dataset_fingerprint=cfg['dataset_fingerprint'],
                   selection_rule=cfg['selection'], student=dict(architecture=data['architecture'], epoch=data['epoch'], **data['validation']),
                   baseline=baseline['selected'],
                   student_minus_baseline_validation_deg=data['validation']['mean_angular_error_deg'] - baseline['selected']['mean_angular_error_deg'],
                   interpretation='Separate fixed student experiment vs archived ResNet18. Single seed; runtime versions may differ. Test is not used for model selection.')
    output.mkdir(parents=True, exist_ok=True)
    destination = output / cfg.get('inference_name', 'mpii_mobilenet_inference.pt')
    keys = ('architecture', 'coordinates', 'model', 'input_profile', 'dataset_metadata',
            'dataset_fingerprint', 'epoch', 'validation', 'training_settings')
    compact = {k: data[k] for k in keys}
    if 'distillation' in data: compact['distillation'] = data['distillation']
    compact.update(artifact_type='inference-only', source_training_checkpoint_sha256=sha256(run / 'best.pt'))
    # Idempotent export: keep an existing verified export, don't change its file hash.
    if destination.exists():
        restored, meta = load_checkpoint(destination)
        if meta.get('source_training_checkpoint_sha256') != compact['source_training_checkpoint_sha256']:
            raise ValueError('Existing inference export belongs to a different best checkpoint')
    else:
        temporary = destination.with_suffix('.tmp')
        torch.save(compact, temporary)
        restored, meta = load_checkpoint(temporary)
    model.eval(); restored.eval()
    probe = torch.linspace(-2, 2, 3 * 128 * 128).reshape(1, 3, 128, 128)
    with torch.inference_mode():
        if not torch.equal(model(probe), restored(probe)):
            raise ValueError('Inference export changed predictions')
    if not destination.exists():
        temporary.replace(destination)
    summary.update(inference_checkpoint_sha256=sha256(destination),
                   inference_checkpoint_bytes=destination.stat().st_size,
                   parameter_count=sum(p.numel() for p in model.parameters()), export_probe_identical=True)
    metrics_path = output / 'test_metrics.json'
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        if metrics['checkpoint_sha256'] != summary['inference_checkpoint_sha256'] or metrics['dataset_metadata'] != data['dataset_metadata']:
            raise ValueError('Test report does not match exported checkpoint/dataset')
        summary['test_comparison'] = dict(student_mean_deg=metrics['mean_angular_error_deg'],
            archived_resnet18_mean_deg=baseline_test['mean_angular_error_deg'],
            student_minus_baseline_deg=metrics['mean_angular_error_deg']-baseline_test['mean_angular_error_deg'],
            cpu_latency_comparison=None, note='CPU comparison pending on same laptop; GPU timing is not CPU timing.')
    (output / 'comparison.json').write_text(json.dumps(summary, indent=2))
    return summary


def backup(run, output, data_root, work, cfg=None):
    """Snapshot completed checkpoints after stopping training; download to persist."""
    cfg = spec() if cfg is None else cfg
    run, output, data_root, work = map(Path, (run, output, data_root, work))
    files = {}
    for name in ('best.pt', 'last.pt', 'config.json', 'history.jsonl', 'environment_history.jsonl'):
        if (run / name).is_file(): files['run/' + name] = run / name
    if not all('run/' + n in files for n in ('best.pt', 'last.pt', 'config.json', 'history.jsonl')):
        raise ValueError('Need both checkpoints, config and history from a completed epoch before backup')
    for name in ('comparison.json', 'test_metrics.json', cfg.get('inference_name', 'mpii_mobilenet_inference.pt')):
        if (output / name).is_file(): files['results/' + name] = output / name
    for name in ('dataset.json', 'train.csv', 'val.csv', 'test.csv'):
        files['data_metadata/' + name] = data_root / name
    files['experiment.json'] = ROOT / cfg.get('config_file', 'configs/mpii_mobilenet_v1.json')
    for name in ('environment.json', 'package_manifest.json'):
        p = work / name if name == 'environment.json' else ROOT / name
        if p.is_file(): files[name] = p
    needed = sum(p.stat().st_size for p in files.values())
    if shutil.disk_usage(work).free < needed + 128 * 1024**2:
        raise ValueError('Insufficient free space for backup')
    artifact = work / cfg.get('backup_name', 'mpii-mobilenet-results.zip')
    temporary = artifact.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for name, p in files.items():
            z.write(p, name); hashes[name] = sha256(p)
        z.writestr('artifact_manifest.json', json.dumps(dict(experiment=cfg['experiment'], sha256=hashes), indent=2))
    temporary.replace(artifact)
    return artifact


def restore_run(archive, run, output, cfg=None):
    """Restore only allowlisted run/results files, verify hashes, refuse rollback."""
    run, output = Path(run), Path(output)
    cfg = spec() if cfg is None else cfg
    allowed = {**{'run/' + n: run / n for n in ('best.pt', 'last.pt', 'config.json', 'history.jsonl', 'environment_history.jsonl')},
               **{'results/' + n: output / n for n in ('comparison.json', 'test_metrics.json', cfg.get('inference_name', 'mpii_mobilenet_inference.pt'))}}
    source = Path(archive).resolve()
    with ExitStack() as stack:
        if source.is_dir():
            def read(name):
                path = source / name
                if path.is_symlink() or not path.resolve().is_relative_to(source):
                    raise ValueError('Unsafe expanded backup path')
                return path.read_bytes()
        else:
            z = stack.enter_context(zipfile.ZipFile(source))
            if len(set(z.namelist())) != len(z.namelist()):
                raise ValueError('Duplicate archive members')
            read = z.read
        manifest = json.loads(read('artifact_manifest.json'))
        if manifest['experiment'] != cfg['experiment']:
            raise ValueError('Wrong experiment backup')
        if not all('run/' + n in manifest['sha256'] for n in ('best.pt', 'last.pt', 'config.json', 'history.jsonl')):
            raise ValueError('Backup needs both checkpoints, config and history')
        pending = []
        for name, target in allowed.items():
            if name not in manifest['sha256']: continue
            contents = read(name)
            if hashlib.sha256(contents).hexdigest() != manifest['sha256'][name]:
                raise ValueError('Backup hash mismatch: ' + name)
            if target.exists():
                if target.is_symlink() or sha256(target) != manifest['sha256'][name]:
                    raise ValueError('Existing file differs; refusing rollback: ' + str(target))
            else:
                pending.append((target, contents))
        for target, contents in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + '.restoring')
            temp.write_bytes(contents); temp.replace(target)
    return len(pending)
