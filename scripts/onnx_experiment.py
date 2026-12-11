"""Frozen FP32 conversion parity and separate-process CPU forward benchmarks.

Export uses existing checkpoints; never trains or changes GUI inference defaults.
Prepared tensor cache is private and keeps PyTorch out of the ORT benchmark process.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_cpu import file_hash, verify_hash, latency_summary, memory_snapshot


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Output is nonempty; preserve evidence and choose a new directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def ort_session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('CPU provider required')
    return session


def vector_angles(a, b):
    """Float64 normalized atan2 avoids near-zero acos FP32 cancellation."""
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.shape[-1] != 3 or not np.isfinite([a, b]).all():
        raise ValueError('Finite matching 3D vectors required')
    an, bn = np.linalg.norm(a, axis=-1, keepdims=True), np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(an < 1e-6) or np.any(bn < 1e-6):
        raise ValueError('Zero vector')
    a, b = a / an, b / bn
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(-1)))


def assess_parity(reference, candidate, target, cfg):
    import numpy as np
    from gaze.learning import vector_direction
    reference, candidate, target = (np.asarray(x) for x in (reference, candidate, target))
    if reference.shape != candidate.shape or reference.ndim != 2 or reference.shape[1] != 3 or not len(reference):
        raise ValueError('Nonempty Nx3 predictions required')
    angles = vector_angles(reference, candidate)
    ref_error, ort_error = vector_angles(reference, target), vector_angles(candidate, target)
    mismatches = [i for i, (a, b) in enumerate(zip(reference, candidate))
                  if vector_direction(a, 15) != vector_direction(b, 15)]
    allclose = bool(np.allclose(reference, candidate, atol=cfg['vector_atol'], rtol=cfg['vector_rtol']))
    delta = float(ort_error.mean() - ref_error.mean())
    norms_ok = bool(np.all(np.abs(np.linalg.norm(candidate, axis=1) - 1) < 1e-5))
    gates = dict(component_allclose=allclose, unit_vectors=norms_ok,
                 prediction_angle=float(angles.max()) <= cfg['max_prediction_angle_deg'],
                 mean_error_delta=abs(delta) <= cfg['max_mean_error_delta_deg'],
                 direction_agreement=len(mismatches) <= cfg['max_direction_disagreements'])
    return dict(passed=all(gates.values()), gates=gates, samples=len(reference),
                max_absolute_component_difference=float(np.abs(reference-candidate).max()),
                max_prediction_angle_deg=float(angles.max()),
                mean_prediction_angle_deg=float(angles.mean()),
                pytorch_mean_angular_error_deg=float(ref_error.mean()),
                onnx_mean_angular_error_deg=float(ort_error.mean()),
                mean_error_delta_deg=delta, direction_disagreements=len(mismatches),
                direction_disagreement_indices=mismatches,
                angular_method='float64 normalized atan2(cross norm, dot) for both runtimes; archived metrics used FP32 acos')


def prepare(args, cfg):
    import numpy as np
    import torch
    import torch._utils
    import onnx
    from gaze.learning import load_checkpoint, angular_error
    from scripts.train import GazeDataset, check_disjoint, dataset_metadata, dataset_fingerprint
    torch.set_num_threads(cfg['threads'])
    torch.set_num_interop_threads(1)
    protocol = json.loads(Path(args.baseline_protocol).read_text())
    verify_hash(args.checkpoint, protocol['checkpoint_sha256'], 'Checkpoint')
    root = Path(args.data)
    metadata, fingerprint = dataset_metadata(root), dataset_fingerprint(root)
    if metadata.get('smoke_test_only') or fingerprint != protocol['dataset_fingerprint']:
        raise ValueError('Expected frozen complete MPII data')
    datasets = [GazeDataset(root / f'{split}.csv') for split in ('train', 'val', 'test')]
    for i in range(3):
        for j in range(i):
            check_disjoint(datasets[i], datasets[j])
    test = datasets[-1]
    if len(test) != protocol['test_samples'] or sorted({r['subject'] for r in test.rows}) != protocol['test_subjects']:
        raise ValueError('Unexpected test subjects/count')
    model, checkpoint = load_checkpoint(args.checkpoint)
    model.eval()
    if (checkpoint.get('dataset_fingerprint') != fingerprint or
        checkpoint.get('input_profile') != protocol['input_profile'] or
        metadata['input_profile'] != protocol['input_profile'] or
        checkpoint['architecture'] != protocol['architecture']):
        raise ValueError('Checkpoint/data contract differs')
    output = fresh_directory(args.output)
    onnx_path = output / 'model.onnx'
    example = test[0][0].unsqueeze(0)
    torch.onnx.export(model, (example,), str(onnx_path), input_names=['image'],
                      output_names=['gaze'], opset_version=cfg['opset'], dynamo=True,
                      external_data=False, report=True, artifacts_dir=str(output), verify=True)
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph, full_check=True)
    for tensor in graph.graph.initializer:
        if tensor.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE,
                               onnx.TensorProto.BFLOAT16):
            raise ValueError('Unexpected floating-point initializer precision')
    onnx.helper.set_model_props(graph, {'checkpoint_sha256': protocol['checkpoint_sha256'],
        'dataset_fingerprint': fingerprint, 'input_profile': protocol['input_profile'],
        'coordinates': 'gaze360', 'preprocessing': 'External shared TRANSFORM: RGB128 ImageNet mean/std',
        'architecture': checkpoint['architecture']})
    onnx.save(graph, str(onnx_path))
    session = ort_session(onnx_path, cfg['threads'])
    if session.get_inputs()[0].shape != cfg['input_shape'] or session.get_outputs()[0].shape != [1, 3]:
        raise ValueError('Exported shape contract differs')
    predictions, candidates, targets = [], [], []
    images_hash = hashlib.sha256()
    cache = output / 'inputs.f32'
    with torch.inference_mode(), cache.open('wb') as stream:
        for index in range(len(test)):
            x, target = test[index]
            x = x.unsqueeze(0)
            array = np.ascontiguousarray(x.numpy(), dtype=np.float32)
            stream.write(array.tobytes())
            a, b = model(x).numpy()[0], session.run(['gaze'], {'image': array})[0][0]
            predictions.append(a); candidates.append(b); targets.append(target.numpy())
            row = test.rows[index]
            images_hash.update(row['path'].encode() + b'\0')
            images_hash.update(bytes.fromhex(file_hash(root / row['path'])))
            if (index + 1) % 500 == 0:
                print(f'Parity: {index + 1}/{len(test)}', flush=True)
    parity = assess_parity(predictions, candidates, targets, cfg)
    # Retain original FP32 acos metric as an explicit archived-baseline cross-check.
    archived_style = angular_error(torch.tensor(np.asarray(predictions)), torch.tensor(np.asarray(targets))).mean().item()
    parity['pytorch_archived_style_mean_deg'] = archived_style
    parity['archived_baseline_reproduced'] = abs(archived_style-protocol['reference_test_mean_angular_error_deg']) < .001
    parity['passed'] = parity['passed'] and parity['archived_baseline_reproduced']
    report = dict(schema='onnx-fp32-parity-v1', created_utc=datetime.now(timezone.utc).isoformat(),
        protocol=cfg, baseline_protocol=protocol, parity=parity,
        onnx_sha256=file_hash(onnx_path), onnx_bytes=onnx_path.stat().st_size,
        checkpoint_bytes=Path(args.checkpoint).stat().st_size,
        inputs_sha256=file_hash(cache), inputs_bytes=cache.stat().st_size,
        test_image_content_sha256=images_hash.hexdigest(),
        packages={p:version(p) for p in ('torch','torchvision','numpy','Pillow','onnx','onnxscript','onnxruntime')},
        source_sha256={p:file_hash(ROOT/p) for p in ('scripts/onnx_experiment.py','gaze/learning.py','scripts/train.py')})
    write_json(output/'parity.json', report)
    print(json.dumps(parity, indent=2), flush=True)
    if not parity['passed']:
        raise RuntimeError('Parity failed; evidence saved; do not deploy or adjust gates using test results')


def benchmark(args, cfg):
    import numpy as np
    bundle = Path(args.bundle)
    report = json.loads((bundle/'parity.json').read_text())
    if not report['parity']['passed'] or report['protocol'] != cfg:
        raise ValueError('Passed matching parity protocol required')
    target = Path(args.output)
    if target.exists():
        raise ValueError('Refusing to overwrite benchmark')
    cache = bundle/'inputs.f32'
    verify_hash(cache, report['inputs_sha256'], 'Prepared tensors')
    count = report['parity']['samples']
    nbytes = int(np.prod(cfg['input_shape'])) * 4
    if cache.stat().st_size != count*nbytes:
        raise ValueError('Invalid tensor cache length')
    start = time.perf_counter()
    if args.runtime == 'torch':
        import torch
        import torch._utils
        from gaze.learning import load_checkpoint
        torch.set_num_threads(cfg['threads']); torch.set_num_interop_threads(1)
        verify_hash(args.checkpoint, report['baseline_protocol']['checkpoint_sha256'], 'Checkpoint')
        model, _ = load_checkpoint(args.checkpoint)
        model.eval()
        def convert(array):
            return torch.from_numpy(array)
        @torch.inference_mode()
        def forward(value):
            return model(value)
        runtime_version = version('torch')
    else:
        verify_hash(bundle/'model.onnx', report['onnx_sha256'], 'ONNX')
        session = ort_session(bundle/'model.onnx', cfg['threads'])
        convert = lambda array: array
        forward = lambda value: session.run(['gaze'], {'image': value})
        runtime_version = version('onnxruntime')
        if 'torch' in sys.modules:
            raise RuntimeError('ORT benchmark must not import torch')
    load_seconds = time.perf_counter() - start
    repeats, timings = [], []
    process_start, wall_start = time.process_time(), time.perf_counter()
    with cache.open('rb') as stream:
        example = convert(np.frombuffer(stream.read(nbytes), dtype=np.float32).copy().reshape(cfg['input_shape']))
        for _ in range(cfg['warmup']):
            forward(example)
        for repeat in range(cfg['repeats']):
            stream.seek(0); times = []
            for _ in range(count):
                x = convert(np.frombuffer(stream.read(nbytes), dtype=np.float32).copy().reshape(cfg['input_shape']))
                start = time.perf_counter_ns()
                forward(x)
                times.append((time.perf_counter_ns()-start)/1e6)
            repeats.append(latency_summary(times)); timings.extend(times)
            print(f'{args.runtime} pass {repeat+1}: {repeats[-1]["mean_ms"]:.3f} ms', flush=True)
    wall = time.perf_counter()-wall_start
    result = dict(schema='onnx-forward-benchmark-v1', runtime=args.runtime, runtime_version=runtime_version,
        created_utc=datetime.now(timezone.utc).isoformat(), protocol=cfg,
        baseline_protocol=report['baseline_protocol'], onnx_sha256=report['onnx_sha256'],
        inputs_sha256=report['inputs_sha256'], samples=count, repeats=repeats,
        forward=latency_summary(timings), memory=memory_snapshot(), import_and_load_seconds=load_seconds,
        process_cpu_seconds=time.process_time()-process_start, measured_loop_wall_seconds=wall,
        environment=dict(platform=platform.platform(), processor=platform.processor(),python=platform.python_version()),
        scope='Fresh process model forward only. Tensor I/O/conversion outside timer; RSS includes runtime/imports. CPU seconds cover warmup, tensor reading and inference. No video/GUI FPS, utilization sampling or Raspberry Pi claim.')
    write_json(target, result)


def main():
    # Dynamo emits Unicode status symbols; Windows redirected cp1252 stdout fails.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','benchmark'])
    parser.add_argument('--config', default=str(ROOT/'configs/onnx_fp32_v1.json'))
    parser.add_argument('--checkpoint')
    parser.add_argument('--baseline-protocol')
    parser.add_argument('--data', default=str(ROOT/'data/mpii_full'))
    parser.add_argument('--bundle')
    parser.add_argument('--runtime', choices=['torch','onnx'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.action == 'prepare':
        if not args.checkpoint or not args.baseline_protocol:
            parser.error('prepare requires --checkpoint and --baseline-protocol')
        prepare(args, cfg)
    else:
        if not args.bundle or not args.runtime or (args.runtime == 'torch' and not args.checkpoint):
            parser.error('benchmark requires --bundle --runtime and --checkpoint for torch')
        benchmark(args, cfg)


if __name__ == '__main__':
    main()
