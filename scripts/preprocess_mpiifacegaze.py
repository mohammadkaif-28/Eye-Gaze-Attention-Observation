"""Prepare MPIIFaceGaze raw Data.zip or extracted Data; never split random frames."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaze.preprocessing import crop_input, mpii_vector

FIELDS = ["path","x","y","z","subject","recording","identity","frame","source","source_sha256"]


class Source:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.zip = ZipFile(self.root) if self.root.is_file() and self.root.suffix.lower()==".zip" else None
        if self.zip:
            self.names = set(self.zip.namelist())
            options = {str(PurePosixPath(n).parent.parent) for n in self.names
                       if re.search(r"(?:^|/)p\d\d/p\d\d\.txt$",n) and not n.startswith("__MACOSX/")}
            if len(options)!=1:
                self.zip.close()
                raise ValueError("ZIP must contain exactly one raw Data directory with pXX/pXX.txt annotations")
            self.prefix = options.pop()
        else:
            if (self.root/"Data").is_dir(): self.root /= "Data"
            if not self.root.is_dir(): raise FileNotFoundError(f"Data directory/ZIP not found: {root}")

    def read(self, relative):
        path = PurePosixPath(relative.replace("\\","/"))
        if path.is_absolute() or ".." in path.parts or ":" in str(path):
            raise ValueError("Unsafe source path")
        if self.zip:
            name = str(PurePosixPath(self.prefix)/path)
            if name not in self.names: raise FileNotFoundError(name)
            return self.zip.read(name)
        source = (self.root/str(path)).resolve()
        if not source.is_relative_to(self.root): raise ValueError("Source escapes dataset root")
        return source.read_bytes()

    def close(self):
        if self.zip: self.zip.close()


def validate_splits(config):
    owner = {}
    for split in ("train","val","test"):
        if not config.get(split): raise ValueError(f"Empty subject list: {split}")
        for subject in config[split]:
            if not re.fullmatch(r"p\d{2}",subject): raise ValueError(f"Invalid subject: {subject}")
            if subject in owner: raise ValueError(f"Subject leakage/duplicate assignment: {subject}")
            owner[subject]=split
    return owner


def prepare(root, output, split_file=None, limit_per_subject=0):
    if limit_per_subject < 0: raise ValueError("limit-per-subject cannot be negative")
    split_file=Path(split_file or Path(__file__).resolve().parents[1]/"configs/mpii_subject_split.json")
    config=json.loads(split_file.read_text(encoding="utf-8")); owners=validate_splits(config)
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError("Output must be empty; use a new directory")
    source=Source(root)
    annotations={}
    try:
        # Check all participant annotation files before writing any output.
        for subject in owners:
            annotations[subject]=source.read(f"{subject}/{subject}.txt").decode("utf-8-sig").splitlines()
        output.mkdir(parents=True,exist_ok=True)
        counts=Counter(); rejected=Counter(); details=[]; rows={s:[] for s in ("train","val","test")}
        seen_paths=set(); seen_hashes={}; total=0
        for subject,split in owners.items():
            (output/"images"/subject).mkdir(parents=True,exist_ok=True)
            lines=[line for line in annotations[subject] if line.strip()]
            if limit_per_subject: lines=lines[:limit_per_subject]
            for index,line in enumerate(lines,1):
                total+=1
                try:
                    tokens=line.split()
                    if len(tokens)!=28: raise ValueError("annotation_columns_not_28")
                    values=np.asarray(tokens[1:27],dtype=float)
                    if not np.isfinite(values).all(): raise ValueError("nonfinite_annotation")
                    relative=f"{subject}/{tokens[0]}"
                    if relative in seen_paths: raise RuntimeError(f"Duplicate annotation: {relative}")
                    seen_paths.add(relative)
                    raw=source.read(relative)
                    digest=hashlib.sha256(raw).hexdigest()
                    if digest in seen_hashes:
                        if seen_hashes[digest]!=split: raise RuntimeError("Identical image bytes found across subject splits")
                        raise ValueError("duplicate_image_bytes_within_split")
                    seen_hashes[digest]=split
                    frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    gaze=mpii_vector(values[20:23],values[23:26])
                    if gaze[2]>=0: raise ValueError("outside_frontal_gaze_domain")
                    crop=crop_input(frame,"landmarks6-face-v1",landmarks=values[2:14].reshape(6,2))
                    name=f"images/{subject}/{index:06d}.jpg"
                    if not cv2.imwrite(str(output/name),crop,[cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise OSError("Cannot write output crop")
                    rows[split].append(dict(zip(FIELDS,[name,*gaze.tolist(),subject,subject,subject,index,relative,digest])))
                    counts[subject]+=1
                except (ValueError,FileNotFoundError,cv2.error) as exc:
                    reason=str(exc); rejected[reason]+=1
                    if len(details)<500: details.append(dict(subject=subject,line=index,reason=reason))
            print(f"{subject}: {counts[subject]}/{len(lines)} accepted ({split})",flush=True)
        for split,entries in rows.items():
            with (output/f"{split}.csv").open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(entries)
        report=dict(dataset="MPIIFaceGaze",annotation_rows=total,counts={k:len(v) for k,v in rows.items()},
                    by_subject=dict(counts),rejected_count=sum(rejected.values()),rejected_reasons=dict(rejected),
                    rejection_examples=details,protocol=config,smoke_test_only=bool(limit_per_subject),
                    input_profile="landmarks6-face-v1",coordinates="gaze360",
                    label_conversion="normalize(gt-fc) * [-1,-1,1]; camera x-right/y-down -> project x-left/y-up",
                    normalization="axis-aligned landmark crop, INTER_AREA 128x128, RGB/ImageNet mean/std in loader; no 3D perspective normalization",
                    limitations="Project subject holdout, not official leave-one-person-out benchmark; frontal domain only")
        (output/"preprocessing_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if not all(rows.values()): raise ValueError("Empty split; inspect preprocessing_report.json")
        metadata=dict(dataset="MPIIFaceGaze",coordinates="gaze360",input_profile="landmarks6-face-v1",
                      image_size=128,protocol=config,smoke_test_only=bool(limit_per_subject))
        # Completion marker: training requires this for the new MPII pipeline.
        (output/"dataset.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        return report
    finally:
        source.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,help="Path to Data.zip or extracted Data directory")
    p.add_argument("--output",required=True)
    p.add_argument("--split-file")
    p.add_argument("--limit-per-subject",type=int,default=0,help="Smoke check only; 0 processes full dataset")
    args=p.parse_args()
    try: prepare(args.root,args.output,args.split_file,args.limit_per_subject)
    except Exception as exc: sys.exit(f"MPIIFaceGaze preparation failed: {exc}")
