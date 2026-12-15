"""Archive only aggregate, verified FP32 parity/benchmark results; no tensors/weights."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.onnx_experiment import fresh_directory, write_json


def summarize(bundles, output):
    rows, reports = [], []
    for name, directory in bundles.items():
        directory = Path(directory)
        parity = json.loads((directory/'parity.json').read_text())
        torch = json.loads((directory/'torch_cpu.json').read_text())
        onnx = json.loads((directory/'onnx_cpu.json').read_text())
        if not parity['parity']['passed']:
            raise ValueError(f'{name}: parity failed')
        for run, runtime in ((torch,'torch'), (onnx,'onnx')):
            if (run['runtime'] != runtime or run['protocol'] != parity['protocol'] or
                run['baseline_protocol'] != parity['baseline_protocol'] or
                run['samples'] != parity['parity']['samples'] or
                run['inputs_sha256'] != parity['inputs_sha256'] or
                run['onnx_sha256'] != parity['onnx_sha256']):
                raise ValueError('Cannot combine mismatched experiment reports')
        p = parity['parity']
        rows.append(dict(model=name, samples=p['samples'], parity_passed=p['passed'],
            pytorch_error_deg=p['pytorch_mean_angular_error_deg'],
            onnx_error_deg=p['onnx_mean_angular_error_deg'],
            max_vector_difference=p['max_absolute_component_difference'],
            max_prediction_angle_deg=p['max_prediction_angle_deg'],
            direction_disagreements=p['direction_disagreements'],
            checkpoint_mb=parity['checkpoint_bytes']/1e6, onnx_mb=parity['onnx_bytes']/1e6,
            pytorch_mean_ms=torch['forward']['mean_ms'], onnx_mean_ms=onnx['forward']['mean_ms'],
            pytorch_p95_ms=torch['forward']['p95_ms'], onnx_p95_ms=onnx['forward']['p95_ms'],
            forward_speedup=torch['forward']['mean_ms']/onnx['forward']['mean_ms'],
            pytorch_peak_rss_mib=torch['memory']['process_lifetime_peak_rss_bytes']/2**20,
            onnx_peak_rss_mib=onnx['memory']['process_lifetime_peak_rss_bytes']/2**20))
        reports.append((name, directory, parity))
    if len({p['test_image_content_sha256'] for _,_,p in reports}) != 1 or len({p['inputs_sha256'] for _,_,p in reports}) != 1:
        raise ValueError('Models were not evaluated on identical inputs')
    output = fresh_directory(output)
    for name, directory, _ in reports:
        target = output/name
        target.mkdir()
        for filename in ('parity.json','torch_cpu.json','onnx_cpu.json'):
            shutil.copy2(directory/filename, target/filename)
    with (output/'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(output/'comparison.json', dict(rows=rows,
        decision='Numerical FP32 conversion verification only. Keep ResNet18 reference; no app replacement.',
        limitations=['Laptop model-forward timing only; no Pi or ONNX video FPS measured.',
                     'Sequential separate processes; power/thermal/background load uncontrolled.',
                     'Peak RSS includes imports/runtime, not full application or model-only memory.',
                     'No training, INT8, new participants or test-driven model selection.']))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resnet18', required=True)
    parser.add_argument('--mobilenet', required=True)
    parser.add_argument('--kd', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    summarize(dict(resnet18=args.resnet18,mobilenet=args.mobilenet,mobilenet_kd=args.kd),args.output)
