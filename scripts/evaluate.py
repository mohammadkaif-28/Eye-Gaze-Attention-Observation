"""Score a validation-selected model once on the held-out test subjects."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from torch.utils.data import DataLoader, SequentialSampler
from scripts.train import GazeDataset, check_disjoint, evaluate, dataset_metadata, dataset_fingerprint
from gaze.learning import load_checkpoint, vector_direction, angular_error

DIRECTIONS = ["left", "right", "up", "down", "towards camera", "indeterminate"]


@torch.inference_mode()
def direction_metrics(model, loader, device, threshold):
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Per-subject evaluation requires manifest-order, unshuffled loading")
    model.eval()
    matrix=np.zeros((6,6),dtype=int)
    errors={name:[] for name in DIRECTIONS}
    subjects={}; offset=0
    for x,y in loader:
        prediction=model(x.to(device)).cpu()
        angular=angular_error(prediction,y).tolist()
        for target,pred,error in zip(y.tolist(),prediction.tolist(),angular):
            actual=vector_direction(target,threshold); guessed=vector_direction(pred,threshold)
            matrix[DIRECTIONS.index(actual),DIRECTIONS.index(guessed)]+=1
            errors[actual].append(error)
            subject=loader.dataset.rows[offset]["subject"] if loader.dataset.rows[offset].get("subject") else "unspecified"
            subjects.setdefault(subject,[]).append(error)
            offset+=1
    return dict(direction_labels=DIRECTIONS,confusion_matrix_true_rows_predicted_columns=matrix.tolist(),
                direction_threshold_deg=threshold,center_definition="towards camera; absolute yaw/pitch below threshold",
                prediction_outside_direction_domain_rate=float(matrix[:,-1].sum()/matrix.sum()),
                per_direction={k:dict(samples=len(v),mean_angular_error_deg=float(np.mean(v)) if v else None) for k,v in errors.items()},
                per_subject={k:dict(samples=len(v),mean_angular_error_deg=float(np.mean(v))) for k,v in subjects.items()},
                note="Dataset crops bypass webcam detection/quality gates; this is not the webcam unavailable rate.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threshold",type=float,default=15,help="Freeze using validation before scoring test")
    args=p.parse_args()
    if not np.isfinite(args.threshold) or args.threshold<=0: raise ValueError("Positive finite threshold required")
    if Path(args.output).exists(): raise ValueError("Report exists; preserve it and choose a new output path")
    torch.set_num_threads(4)
    root=Path(args.data); metadata=dataset_metadata(root)
    if metadata.get("smoke_test_only"): raise ValueError("Smoke subsets cannot produce a final test report")
    test=GazeDataset(root/"test.csv")
    for split in ("train","val"):
        check_disjoint(test,GazeDataset(root/f"{split}.csv"))
    model,checkpoint=load_checkpoint(args.checkpoint)
    if checkpoint.get("dataset_fingerprint")!=dataset_fingerprint(root):
        raise ValueError("Checkpoint and dataset fingerprint differ; use the held-out split of the same experiment")
    if checkpoint.get("input_profile")!=metadata["input_profile"]:
        raise ValueError("Checkpoint and evaluation crop profiles differ")
    device=torch.device(args.device); model.to(device)
    loader=DataLoader(test,batch_size=32,num_workers=0)
    metrics=evaluate(model,loader,device)
    metrics.update(direction_metrics(model,loader,device,args.threshold))
    metrics.update(dataset_metadata=metadata,architecture=checkpoint["architecture"],
                   checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                   scope="Project dataset protocol; not official MPIIFaceGaze LOPO or clinical validation")
    dest=Path(args.output); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))

if __name__ == "__main__":
    try: main()
    except Exception as exc: sys.exit(f"Evaluation failed: {exc}")
