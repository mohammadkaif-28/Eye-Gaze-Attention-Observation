"""CPU-default supervised training; resume, validation selection and early stopping."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from gaze.learning import TRANSFORM, angular_error, load_checkpoint, build_model, ARCHITECTURES
from gaze.preprocessing import PROFILES


class GazeDataset(Dataset):
    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve()
        with self.manifest.open(encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"Empty dataset: {manifest}")
        for row in self.rows:
            path = (self.manifest.parent/row["path"]).resolve()
            if not path.is_relative_to(self.manifest.parent) or not path.is_file():
                raise ValueError(f"Missing or unsafe image: {row['path']}")
            vec = np.array([float(row[k]) for k in ("x","y","z")])
            if not np.isfinite(vec).all() or abs(np.linalg.norm(vec)-1) > .01:
                raise ValueError("Manifest contains invalid/non-unit gaze labels")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        try:
            with Image.open(self.manifest.parent/row["path"]) as image:
                x = TRANSFORM(image.convert("RGB"))
            return x,torch.tensor([float(row[k]) for k in ("x","y","z")],dtype=torch.float32)
        except OSError as exc:
            raise RuntimeError(f"Unreadable training image {row['path']}: {exc}") from exc


def check_disjoint(a,b):
    columns_to_check = [("path",),("recording","identity")]
    for key in ("subject", "source_sha256"):
        if all(row.get(key) for row in a.rows+b.rows): columns_to_check.append((key,))
    for columns in columns_to_check:
        left = {tuple(row[k] for k in columns) for row in a.rows}
        right = {tuple(row[k] for k in columns) for row in b.rows}
        if left & right:
            raise ValueError(f"Split leakage in {columns}; keep subjects and images disjoint")


def dataset_metadata(root):
    path = Path(root)/"dataset.json"
    if not path.is_file():
        raise ValueError("dataset.json completion marker missing; rerun the dataset preprocessor into a new folder")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("coordinates") != "gaze360" or data.get("input_profile") not in PROFILES or data.get("image_size") != 128:
        raise ValueError("Unsupported dataset coordinate/input contract")
    return data


def dataset_fingerprint(root):
    digest = hashlib.sha256()
    for name in ("dataset.json", "train.csv", "val.csv", "test.csv"):
        digest.update(name.encode()); digest.update((Path(root)/name).read_bytes())
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    errors=[]
    for x,y in loader:
        errors.extend(angular_error(model(x.to(device)),y.to(device)).cpu().tolist())
    if not errors or not np.isfinite(errors).all():
        raise ValueError("Evaluation produced no finite metrics")
    return dict(samples=len(errors),mean_angular_error_deg=float(np.mean(errors)),
                median_angular_error_deg=float(np.median(errors)),
                p90_angular_error_deg=float(np.percentile(errors,90)))


def atomic_save(value,path):
    temporary=path.with_suffix(".tmp")
    torch.save(value,temporary)
    temporary.replace(path)


def train(args):
    if min(args.epochs,args.batch_size,args.patience,args.threads) < 1 or args.lr <= 0:
        raise ValueError("epochs, batch size, patience, threads and learning rate must be positive")
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device(args.device)
    root=Path(args.data)
    metadata=dataset_metadata(root)
    if metadata.get("smoke_test_only") and not getattr(args,"allow_smoke",False):
        raise ValueError("Smoke subset cannot be used for an accuracy run; preprocess full data or explicitly pass --allow-smoke for plumbing checks")
    architecture=getattr(args,"architecture","gazenet-v1")
    pretrained=getattr(args,"pretrained",False)
    workers=getattr(args,"workers",0)
    if workers < 0: raise ValueError("workers cannot be negative")
    if device.type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; enable a Kaggle GPU or use --device cpu for a smoke check")
    train_set,val_set=GazeDataset(root/"train.csv"),GazeDataset(root/"val.csv")
    check_disjoint(train_set,val_set)
    # Check identities/paths only: no test predictions or model selection on test data.
    test_set=GazeDataset(root/"test.csv")
    check_disjoint(train_set,test_set); check_disjoint(val_set,test_set)
    fingerprint=dataset_fingerprint(root)
    teacher_path=getattr(args,"teacher",None)
    distillation=None
    if teacher_path:
        alpha=getattr(args,"kd_alpha",.25)
        if not 0 < alpha < 1 or architecture != 'mobilenetv3-small-v1':
            raise ValueError('KD requires MobileNetV3-Small and 0 < kd-alpha < 1')
        distillation=dict(method='output-vector-cosine-v1',alpha=alpha,
                          teacher_architecture='resnet18-v1',
                          teacher_sha256=getattr(args,'teacher_sha256',None))
    generator=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(train_set,batch_size=args.batch_size,shuffle=True,num_workers=workers,generator=generator)
    val_loader=DataLoader(val_set,batch_size=args.batch_size,num_workers=workers)
    model=build_model(architecture,pretrained=pretrained and not args.resume).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
    start,best,stale=0,float("inf"),0
    output=Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Run folder is not empty. Use a new --output or --resume last.pt")
    output.mkdir(parents=True,exist_ok=True)
    if args.resume:
        if Path(args.resume).resolve().parent != output.resolve():
            raise ValueError("Resume into the same --output folder to preserve best.pt and training history")
        model,data=load_checkpoint(args.resume)
        model.to(device)
        if data["dataset_fingerprint"] != fingerprint:
            raise ValueError("Resume dataset differs from checkpoint")
        if data["architecture"] != architecture or data.get("input_profile") != metadata["input_profile"]:
            raise ValueError("Resume model/input profile differs from checkpoint")
        settings=dict(batch_size=args.batch_size,lr=args.lr,seed=args.seed,pretrained=pretrained)
        if data.get("training_settings") != settings:
            raise ValueError("Resume must preserve batch size, learning rate, seed and pretrained flag")
        if data.get('distillation') != distillation:
            raise ValueError('Resume must preserve distillation method, alpha and teacher hash')
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
        optimizer.load_state_dict(data["optimizer"])
        start,best,stale=data["epoch"],data["best"],data["stale"]
        torch.set_rng_state(data["rng"])
        generator.set_state(data["loader_rng"])
        if device.type=="cuda" and data.get("cuda_rng"):
            if len(data["cuda_rng"])==torch.cuda.device_count(): torch.cuda.set_rng_state_all(data["cuda_rng"])
    if start >= args.epochs:
        raise ValueError("--epochs is the total target and must exceed the resumed epoch")
    teacher=None
    if distillation:
        from gaze.distillation import load_teacher, gaze_distillation_loss
        teacher=load_teacher(teacher_path,distillation['teacher_sha256'],fingerprint,metadata,device)
    (output/"config.json").write_text(json.dumps(vars(args),indent=2),encoding="utf-8")
    for epoch in range(start,args.epochs):
        model.train(); loss_sum=0; label_sum=0; teacher_sum=0; n=0; begin=time.monotonic()
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction=model(x)
            if teacher is None:
                loss=(1-(prediction*y).sum(-1)).mean()
            else:
                with torch.no_grad(): teacher_prediction=teacher(x)
                loss,label_loss,teacher_loss=gaze_distillation_loss(prediction,y,teacher_prediction,distillation['alpha'])
                label_sum+=label_loss.item()*len(x); teacher_sum+=teacher_loss.item()*len(x)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss. Last completed epoch remains available.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            loss_sum+=loss.item()*len(x); n+=len(x)
        metrics=evaluate(model,val_loader,device)
        improved=metrics["mean_angular_error_deg"] < best
        best=min(best,metrics["mean_angular_error_deg"])
        stale=0 if improved else stale+1
        checkpoint=dict(architecture=architecture,coordinates="gaze360",model=model.state_dict(),
            optimizer=optimizer.state_dict(),epoch=epoch+1,best=best,stale=stale,
            dataset_fingerprint=fingerprint,rng=torch.get_rng_state(),loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
            input_profile=metadata["input_profile"],dataset_metadata=metadata,
            training_settings=dict(batch_size=args.batch_size,lr=args.lr,seed=args.seed,pretrained=pretrained),
            validation=metrics)
        if distillation: checkpoint['distillation']=distillation
        atomic_save(checkpoint,output/"last.pt")
        if improved:
            atomic_save(checkpoint,output/"best.pt")
        entry=dict(epoch=epoch+1,train_cosine_loss=loss_sum/n,seconds=time.monotonic()-begin,**metrics)
        if distillation:
            entry.update(train_ground_truth_cosine_loss=label_sum/n,train_teacher_cosine_loss=teacher_sum/n,
                         kd_alpha=distillation['alpha'])
        with (output/"history.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(entry)+"\n")
        print(json.dumps(entry),flush=True)
        if stale >= args.patience:
            print("Early stopping: validation did not improve."); break


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/processed")
    p.add_argument("--output",default="runs/gaze360")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--patience",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--resume")
    p.add_argument("--architecture",choices=ARCHITECTURES,default="gazenet-v1")
    p.add_argument("--pretrained",action="store_true",help="ImageNet initialization for ResNet18/MobileNetV3-Small; initial run downloads weights")
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--allow-smoke",action="store_true",help="Only for testing pipeline mechanics; not reportable accuracy")
    p.add_argument('--teacher',help='Optional frozen ResNet18 checkpoint for output-vector distillation')
    p.add_argument('--teacher-sha256',help='Required exact teacher hash when using --teacher')
    p.add_argument('--kd-alpha',type=float,default=.25,help='Teacher loss weight; ground truth weight is 1-alpha')
    try: train(p.parse_args())
    except KeyboardInterrupt: sys.exit("Stopped. Resume from last.pt (last completed epoch).")
    except Exception as exc: sys.exit(f"Training failed: {exc}")
