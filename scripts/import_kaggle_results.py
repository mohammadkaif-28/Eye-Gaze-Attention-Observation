"""Verify a Kaggle result bundle and export a smaller CPU inference checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from gaze.learning import load_checkpoint, Predictor


def import_results(archive, output):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; existing imports are preserved")
    output.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        if len(set(z.namelist()))!=len(z.namelist()):raise ValueError("Duplicate ZIP entries")
        metrics=json.loads(z.read("test_metrics.json"))
        comparison=json.loads(z.read("comparison.json"))
        required=["environment.json","comparison.json","test_metrics.json","mpii_best.pt",
                  "data_metadata/dataset.json","data_metadata/train.csv","data_metadata/val.csv","data_metadata/test.csv",
                  "gazenet/config.json","gazenet/history.jsonl","resnet18_imagenet/config.json","resnet18_imagenet/history.jsonl"]
        # Extract only known result files, never arbitrary paths supplied by a ZIP.
        for name in required:
            target=output/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(name))
    original=output/"mpii_best.pt"
    checkpoint_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    if checkpoint_hash!=metrics["checkpoint_sha256"]:raise ValueError("Checkpoint SHA256 does not match test report")
    fingerprint=hashlib.sha256()
    for name in ("dataset.json","train.csv","val.csv","test.csv"):
        fingerprint.update(name.encode());fingerprint.update((output/"data_metadata"/name).read_bytes())
    torch.set_num_threads(2)
    model,data=load_checkpoint(original)
    if data["dataset_fingerprint"]!=fingerprint.hexdigest() or data["dataset_fingerprint"]!=comparison["dataset_fingerprint"]:
        raise ValueError("Checkpoint, comparison and manifests disagree")
    selected=comparison["selected"]
    if data["architecture"]!=selected["architecture"] or data["architecture"]!=metrics["architecture"] or data["epoch"]!=selected["epoch"]:
        raise ValueError("Selected model metadata does not match checkpoint")
    if data["dataset_metadata"]!=metrics["dataset_metadata"] or data["validation"]!={key:selected[key] for key in data["validation"]}:
        raise ValueError("Checkpoint and reported dataset/validation metrics disagree")
    keys=("architecture","coordinates","model","input_profile","dataset_metadata","dataset_fingerprint","epoch","validation","training_settings")
    compact={key:data[key] for key in keys if key in data}
    compact.update(artifact_type="inference-only",source_training_checkpoint_sha256=checkpoint_hash)
    destination=output/"mpii_resnet18_inference.pt"
    torch.save(compact,destination)
    predictor=Predictor(destination)
    model.eval()
    probe=torch.zeros(1,3,128,128)
    with torch.inference_mode():
        expected=model(probe);actual=predictor.model(probe)
    if not torch.isfinite(actual).all() or not torch.equal(expected,actual):
        raise ValueError("Inference export changed model predictions")
    report=dict(source_checkpoint_sha256=checkpoint_hash,
                inference_checkpoint_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                dataset_fingerprint=fingerprint.hexdigest(),architecture=data["architecture"],epoch=data["epoch"],
                input_profile=predictor.input_profile,original_bytes=original.stat().st_size,
                inference_bytes=destination.stat().st_size,numerically_identical_probe=True,
                inference_checkpoint=str(destination),cpu_load="passed",
                note="Optimizer/RNG state removed only from inference export; original training artifact preserved. No webcam accuracy claim.")
    (output/"import_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    try:import_results(args.archive,args.output)
    except Exception as exc:sys.exit(f"Result import failed: {exc}")
