"""Small paired-eye RT-BENE pilot, separate from the desktop landmark trial."""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


def pairs(root, subject):
    key = f"s{subject:03d}"
    with (root / f"{key}_blink_labels.csv").open(newline="") as f:
        labels = list(csv.reader(f))
    images = {}
    with tarfile.open(root / f"{key}_noglasses_eyes.tar") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".png"):
                continue
            if entry.size > 1_000_000:
                raise ValueError("Unexpectedly large patch")
            data = np.frombuffer(archive.extractfile(entry).read(), np.uint8)
            gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(entry.name)
            patch = cv2.resize(gray, (48, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
            images[Path(entry.name).name] = (patch-patch.mean()) / max(8., float(patch.std()))
    x, y = [], []
    for name, label in labels:
        if label == "0.5":
            continue
        if label not in ("0.0", "1.0") or not name.startswith("left_"):
            raise ValueError("Unknown label or filename")
        x.append(np.stack([images[name], images[name.replace("left_", "right_", 1)]]))
        y.append(int(float(label)))
    return torch.from_numpy(np.stack(x)), torch.tensor(y)


def train(root, subjects, validation, output):
    with (root / "rt_bene_subjects.csv").open(newline="") as f:
        split = {int(row[0]): row[4] for row in csv.reader(f)}
    if split[validation] != "validation" or any(split[i] != "training" for i in subjects):
        raise ValueError("Use separate official training and validation participants")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x,y = (torch.cat(items) for items in zip(*(pairs(root,i) for i in subjects)))
    vx,vy = pairs(root, validation)
    net = nn.Sequential(nn.Conv2d(2,12,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(12,24,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(24,32,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2,4)),
                        nn.Flatten(), nn.Linear(256,2))
    loss = nn.CrossEntropyLoss(weight=1/torch.bincount(y).float())
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    for epoch in range(8):
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            loss(net(x[idx]),y[idx]).backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        pred = torch.cat([net(batch).argmax(1) for batch in vx.split(64)])
    tn,fp,fn,tp = torch.bincount(2*vy+pred,minlength=4).tolist()
    report = dict(train=subjects, validation=validation, train_count=len(y), validation_count=len(vy),
                  tn=tn, fp=fp, fn=fn, tp=tp, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                  f1=2*tp/max(1,2*tp+fp+fn), seed=42, epochs=8)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(),output/"eye_cnn.pt")
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/rtbene_pilot"))
    parser.add_argument("--train",type=int,nargs="+",default=[3,7,12])
    parser.add_argument("--validation",type=int,default=15)
    parser.add_argument("--output",type=Path,default=Path("runs/rtbene_pilot"))
    args = parser.parse_args()
    train(args.root,args.train,args.validation,args.output)
