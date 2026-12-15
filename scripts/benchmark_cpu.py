"""Reproduce the frozen CPU baseline; run dataset and video in separate processes.

No downloads, training, camera capture or changes to application defaults.
Video throughput includes decoding but excludes GUI, capture, recording and export.
"""
import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hash(path, expected, description):
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f'{description} hash differs from frozen protocol; do not compare this run as the same baseline')
    return actual


def memory_snapshot():
    """OS process RSS high-water mark, including imports/startup, not tensor RAM."""
    if os.name == 'nt':
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(current_rss_bytes=counters.WorkingSetSize,
                    process_lifetime_peak_rss_bytes=counters.PeakWorkingSetSize,
                    source='Windows GetProcessMemoryInfo / PeakWorkingSetSize')
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak *= 1 if sys.platform == 'darwin' else 1024
    return dict(current_rss_bytes=None, process_lifetime_peak_rss_bytes=int(peak),
                source='getrusage(RUSAGE_SELF).ru_maxrss; current RSS not sampled')


def latency_summary(milliseconds):
    import numpy as np
    values = np.asarray(milliseconds, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Need nonempty finite positive timing samples')
    return dict(calls=len(values), total_seconds=float(values.sum() / 1000),
                mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                p90_ms=float(np.percentile(values, 90)), p95_ms=float(np.percentile(values, 95)),
                serial_calls_per_second=float(1000 * len(values) / values.sum()))


def observation_coverage(intervals, start, end):
    if end <= start:
        raise ValueError('No observation time after calibration')
    available = sum(max(0., min(i.end, end) - max(i.start, start))
                    for i in intervals if i.status == 'valid')
    duration = end - start
    return dict(observation_seconds=duration, available_seconds=available,
                unavailable_seconds=duration - available,
                unavailable_time_rate=(duration - available) / duration,
                note='Duration-weighted timeline coverage after calibration; not accuracy')


def timed_call(function, timings):
    def call(*args, **kwargs):
        start = time.perf_counter_ns()
        result = function(*args, **kwargs)
        timings.append((time.perf_counter_ns() - start) / 1e6)
        return result
    return call


def environment(torch):
    cpu = platform.processor()
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    elif Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    return dict(platform=platform.platform(), machine=platform.machine(), cpu=cpu,
                logical_cpus=os.cpu_count(), python=platform.python_version(),
                packages={name: version(name) for name in ('torch', 'torchvision', 'numpy', 'Pillow')},
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                device='cpu', precision='float32', batch_size=1,
                power_and_background_load='Uncontrolled local machine; repeat on target hardware')


def dataset_benchmark(args, protocol, torch):
    import numpy as np
    from gaze.learning import load_checkpoint, angular_error, vector_direction
    from scripts.train import GazeDataset, check_disjoint, dataset_fingerprint, dataset_metadata
    root = Path(args.data)
    metadata = dataset_metadata(root)
    fingerprint = dataset_fingerprint(root)
    if metadata.get('smoke_test_only') or fingerprint != protocol['dataset_fingerprint']:
        raise ValueError('Expected the complete frozen MPII dataset fingerprint')
    if metadata['input_profile'] != protocol['input_profile']:
        raise ValueError('Dataset crop profile differs')
    test = GazeDataset(root / 'test.csv')
    train, val = GazeDataset(root / 'train.csv'), GazeDataset(root / 'val.csv')
    check_disjoint(train, val)
    check_disjoint(train, test)
    check_disjoint(val, test)
    del train, val
    subjects = sorted({row['subject'] for row in test.rows})
    if subjects != protocol['test_subjects'] or len(test) != protocol['test_samples']:
        raise ValueError('Unexpected test participants/count')
    # Content fingerprint adds protection beyond the manifest fingerprint.
    image_digest = hashlib.sha256()
    for row in test.rows:
        image_digest.update(row['path'].encode() + b'\0')
        image_digest.update(bytes.fromhex(file_hash(root / row['path'])))
    start = time.perf_counter()
    model, checkpoint = load_checkpoint(args.checkpoint)
    model.eval()
    load_seconds = time.perf_counter() - start
    if (checkpoint.get('dataset_fingerprint') != fingerprint or
            checkpoint.get('input_profile') != protocol['input_profile'] or
            checkpoint['architecture'] != protocol['architecture']):
        raise ValueError('Checkpoint metadata differs from frozen dataset/model')
    errors, by_subject, repeats, all_times = [], {}, [], []
    labels = ['left', 'right', 'up', 'down', 'towards camera', 'indeterminate']
    matrix = np.zeros((6, 6), dtype=int)
    with torch.inference_mode():
        x, _ = test[0]
        x = x.unsqueeze(0)
        for _ in range(protocol['warmup_forwards']):
            model(x)
        for repeat in range(protocol['repeats']):
            timings = []
            for index in range(len(test)):
                x, target = test[index]
                x = x.unsqueeze(0)
                start = time.perf_counter_ns()
                prediction = model(x)
                timings.append((time.perf_counter_ns() - start) / 1e6)
                if repeat == 0:
                    error = angular_error(prediction, target.unsqueeze(0)).item()
                    if not np.isfinite(error):
                        raise ValueError('Nonfinite angular error')
                    errors.append(error)
                    by_subject.setdefault(test.rows[index]['subject'], []).append(error)
                    actual = vector_direction(target, protocol['dataset_direction_threshold_deg'])
                    predicted = vector_direction(prediction[0], protocol['dataset_direction_threshold_deg'])
                    matrix[labels.index(actual), labels.index(predicted)] += 1
            repeats.append(latency_summary(timings))
            all_times.extend(timings)
            print(f'Dataset pass {repeat + 1}/{protocol["repeats"]}: '
                  f'{repeats[-1]["mean_ms"]:.3f} ms per forward', flush=True)
    return dict(dataset_metadata=metadata, dataset_fingerprint=fingerprint,
                test_image_content_sha256=image_digest.hexdigest(), test_subjects=subjects,
                accuracy=dict(samples=len(errors), mean_angular_error_deg=float(np.mean(errors)),
                              median_angular_error_deg=float(np.median(errors)),
                              p90_angular_error_deg=float(np.percentile(errors, 90)),
                              difference_from_archived_mean_deg=float(np.mean(errors)) - protocol['reference_test_mean_angular_error_deg'],
                              per_subject={k: dict(samples=len(v), mean_angular_error_deg=float(np.mean(v)))
                                           for k, v in by_subject.items()},
                              direction_labels=labels, confusion_matrix_true_rows_predicted_columns=matrix.tolist(),
                              direction_threshold_deg=protocol['dataset_direction_threshold_deg']),
                forward_latency=latency_summary(all_times), repeat_latency=repeats,
                parameter_count=sum(p.numel() for p in model.parameters()),
                parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                model_load_seconds=load_seconds, warmup_forwards=protocol['warmup_forwards'],
                timing_scope='Warmed CPU forward only, batch 1; no image I/O, transforms, detection or display. Every test image in manifest order, three passes. Accuracy evaluated on first pass only; no test-based tuning.')


def video_benchmark(args, protocol, torch):
    import gc
    import cv2
    from gaze.calibration import RecordedCalibration
    from gaze.core import Timeline
    from gaze.video import saved_frames, resize
    from gaze.vision import Estimator
    cv2.setNumThreads(protocol['opencv_threads'])
    verify_hash(args.video, protocol['video_sha256'], 'Development video')
    verify_hash(args.face_model, protocol['face_model_sha256'], 'Face asset')
    repeats = []
    for repeat in range(protocol['repeats']):
        start = time.perf_counter()
        estimator = Estimator(args.face_model, args.checkpoint, threshold=protocol['video_direction_threshold_deg'],
                              eye_visibility=protocol['eye_visibility'])
        if getattr(args, 'onnx_model', None):
            from scripts.onnx_experiment import ort_session
            parity = json.loads((ROOT / 'docs/results/onnx_fp32_20261210/resnet18/parity.json').read_text())
            if not parity['parity']['passed'] or parity['baseline_protocol']['checkpoint_sha256'] != protocol['checkpoint_sha256']:
                raise ValueError('Expected parity-verified ResNet18 checkpoint')
            verify_hash(args.onnx_model, parity['onnx_sha256'], 'ONNX graph')
            session = ort_session(args.onnx_model, protocol['torch_threads'])

            class OrtForward(torch.nn.Module):
                def forward(self, tensor):
                    vector, = session.run(['gaze'], {'image': tensor.numpy()})
                    return torch.from_numpy(vector)

            estimator.predictor.model = OrtForward()
        initialization_seconds = time.perf_counter() - start
        stages = {k: [] for k in ('decode', 'resize', 'estimator', 'landmarker', 'gaze_crop_transform_forward_angles', 'gaze_forward')}
        original_detect = estimator.detector.detect_for_video
        original_predict = estimator.predictor.predict_frame
        original_forward = estimator.predictor.model.forward
        estimator.detector.detect_for_video = timed_call(estimator.detector.detect_for_video, stages['landmarker'])
        estimator.predictor.predict_frame = timed_call(estimator.predictor.predict_frame, stages['gaze_crop_transform_forward_angles'])
        estimator.predictor.model.forward = timed_call(estimator.predictor.model.forward, stages['gaze_forward'])
        calibration = RecordedCalibration(*protocol['recorded_calibration_seconds'])
        timeline, reasons, frame_count = Timeline(), Counter(), 0
        source = saved_frames(args.video)
        last_end = None
        loop_start = time.perf_counter()
        try:
            while True:
                tick = time.perf_counter_ns()
                try:
                    start, end, frame = next(source)
                except StopIteration:
                    break
                stages['decode'].append((time.perf_counter_ns() - tick) / 1e6)
                tick = time.perf_counter_ns()
                frame = resize(frame)
                stages['resize'].append((time.perf_counter_ns() - tick) / 1e6)
                phase = calibration.before_frame(estimator, start)
                tick = time.perf_counter_ns()
                obs, _ = estimator.process(frame, start)
                stages['estimator'].append((time.perf_counter_ns() - tick) / 1e6)
                obs = calibration.observation(obs, phase)
                timeline.add(start, end, obs)
                if phase == 'observation' and obs.status != 'valid':
                    reasons[obs.reason] += 1
                last_end = end
                frame_count += 1
                if frame_count % 600 == 0:
                    print(f'Video pass {repeat + 1}: {frame_count} frames processed', flush=True)
            calibration.finish(estimator, last_end)
            intervals = timeline.finish()
            wall_seconds = time.perf_counter() - loop_start
            if not stages['gaze_forward']:
                raise ValueError('No gaze forwards executed; cannot claim pipeline speed')
            result = dict(frames=frame_count, source_duration_seconds=last_end,
                          loop_wall_seconds=wall_seconds, headless_processing_fps=frame_count / wall_seconds,
                          initialization_seconds=initialization_seconds,
                          fps_including_initialization=frame_count / (wall_seconds + initialization_seconds),
                          stages={k: latency_summary(v) for k, v in stages.items()},
                          gaze_forward_call_fraction=len(stages['gaze_forward']) / frame_count,
                          coverage=observation_coverage(intervals, calibration.end, last_end),
                          rejected_observation_frame_reasons=dict(reasons),
                          model_metadata=estimator.model_metadata())
            repeats.append(result)
            print(f'Video pass {repeat + 1}/{protocol["repeats"]}: {frame_count} frames, '
                  f'{result["headless_processing_fps"]:.2f} processing FPS', flush=True)
        finally:
            # Break wrapper -> bound-method -> model cycles before the next load.
            estimator.detector.detect_for_video = original_detect
            estimator.predictor.predict_frame = original_predict
            estimator.predictor.model.forward = original_forward
            source.close()
            estimator.close()
            del estimator, original_detect, original_predict, original_forward
            gc.collect()
    return dict(video_alias=protocol['video_alias'], video_sha256=protocol['video_sha256'],
                face_model_sha256=protocol['face_model_sha256'], repeats=repeats,
                aggregate_headless_processing_fps=sum(r['frames'] for r in repeats) / sum(r['loop_wall_seconds'] for r in repeats),
                opencv_threads=cv2.getNumThreads(),
                packages={name: version(name) for name in ('mediapipe', 'av')}, opencv_version=cv2.__version__,
                timing_scope='Sequential saved-video decode, resize, estimator, calibration and timeline. Includes detector startup frames; no skipped frames or artificial pacing. Excludes imports, GUI/display, live capture, recording, report serialization and model initialization (reported separately).',
                stage_note='Estimator includes landmarker and gaze pipeline; gaze pipeline includes gaze forward. Nested timings must not be summed. Frames rejected by quality gates skip gaze inference.',
                accuracy_note='Existing development video, no complete gaze ground truth: coverage only; not new webcam accuracy or blink evaluation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['dataset', 'video'])
    parser.add_argument('--protocol', default=str(ROOT / 'configs/cpu_baseline_v1.json'))
    parser.add_argument('--checkpoint', default=str(ROOT / 'models/mpii_resnet18.pt'))
    parser.add_argument('--data', default=str(ROOT / 'data/mpii_full'))
    parser.add_argument('--onnx-model', help='Verified ResNet18 FP32 graph for recorded-video benchmarking')
    parser.add_argument('--video')
    parser.add_argument('--face-model')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Report already exists; choose a new path to preserve measurements')
    if args.mode == 'video' and (not args.video or not args.face_model):
        raise ValueError('Video mode needs --video and --face-model; it never opens a camera')
    if args.onnx_model and args.mode != 'video':
        parser.error('--onnx-model requires video mode')
    protocol = json.loads(Path(args.protocol).read_text())
    if protocol['batch_size'] != 1 or min(protocol[k] for k in ('repeats', 'warmup_forwards', 'torch_threads', 'torch_interop_threads', 'opencv_threads')) < 1:
        raise ValueError('Protocol requires batch 1 and positive thread/warmup/repeat counts')
    checkpoint_hash = verify_hash(args.checkpoint, protocol['checkpoint_sha256'], 'Checkpoint')
    import torch
    torch.set_num_threads(protocol['torch_threads'])
    torch.set_num_interop_threads(protocol['torch_interop_threads'])
    memory_before = memory_snapshot()
    result = dataset_benchmark(args, protocol, torch) if args.mode == 'dataset' else video_benchmark(args, protocol, torch)
    report = dict(schema='cpu-benchmark-v1', mode=args.mode, created_utc=datetime.now(timezone.utc).isoformat(),
                  protocol=protocol, protocol_sha256=file_hash(args.protocol),
                  checkpoint_sha256=checkpoint_hash, checkpoint_file_bytes=Path(args.checkpoint).stat().st_size,
                  environment=environment(torch), memory_before_workload=memory_before, memory_after_workload=memory_snapshot(),
                  memory_scope='Fresh CLI process lifetime OS peak RSS, including imports, checkpoint load, metadata and benchmark overhead; not model-only memory or full GUI RAM.',
                  source_sha256={str(path.relative_to(ROOT)).replace('\\', '/'): file_hash(path)
                                 for path in [Path(__file__).resolve(), *sorted((ROOT / 'gaze').glob('*.py')), ROOT / 'scripts/train.py']},
                  result=result, limitations=['Laptop/host CPU only; no Raspberry Pi measurement.',
                                             'Full live GUI FPS and GUI RAM remain unmeasured.',
                                             'Single machine session; power, temperature and competing applications are not controlled.'])
    report['gaze_runtime'] = 'onnxruntime' if args.onnx_model else 'pytorch'
    if args.onnx_model:
        report['onnx_sha256'] = file_hash(args.onnx_model)
        report['onnxruntime_version'] = version('onnxruntime')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('Saved:', output, flush=True)
    print('Process peak RSS MiB:', round(report['memory_after_workload']['process_lifetime_peak_rss_bytes'] / 1024**2, 2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Benchmark interrupted; no completed report was written.')
    except Exception as exc:
        sys.exit(f'CPU benchmark failed: {type(exc).__name__}: {exc}')
