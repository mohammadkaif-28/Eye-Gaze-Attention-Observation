"""Bounded input discovery and resumable, atomic copying of prepared MPII crops."""
from collections import deque
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from zipfile import ZipFile


def discover_prepared(root, log=print):
    queue=deque([(Path(root),0)])
    folders=[]; archives=[]; visited=0
    skip={"images",".git",".venv","__pycache__","site-packages","node_modules"}
    while queue:
        folder,depth=queue.popleft();visited+=1
        if visited>500: raise ValueError("Too many input folders. Set SOURCE_OVERRIDE to the exact prepared folder or ZIP.")
        log(f"Checking input folder: {folder}",flush=True)
        with os.scandir(folder) as entries: items=list(entries)
        names={entry.name:entry for entry in items}
        if "dataset.json" in names:
            metadata=json.loads(Path(names["dataset.json"].path).read_text(encoding="utf-8"))
            if metadata.get("dataset")=="MPIIFaceGaze":
                folders.append(folder)
                continue  # Never descend into a dataset's thousands of image files.
        for entry in items:
            if entry.name=="mpii-processed.zip" and entry.is_file(follow_symlinks=False):
                archives.append(Path(entry.path))
            elif depth<6 and entry.name not in skip and not (len(entry.name)==3 and entry.name[0]=="p" and entry.name[1:].isdigit()):
                if entry.is_dir(follow_symlinks=False):queue.append((Path(entry.path),depth+1))
    candidates=folders or archives
    if len(candidates)!=1:
        raise ValueError(f"Expected one prepared MPII input, found {candidates}. Set SOURCE_OVERRIDE explicitly.")
    return candidates[0]


def prepare_local(input_root, destination, source_override=None, log=print):
    log("Stage 1/3: locating prepared MPII data (image folders are not scanned)",flush=True)
    source=Path(source_override) if source_override else discover_prepared(input_root,log)
    destination=Path(destination).resolve()
    if source.resolve()==destination: raise ValueError("Source and local destination must differ")
    archive=ZipFile(source) if source.is_file() else None
    def read(name):
        return archive.read(name) if archive else (source/name).read_bytes()
    def safe_path(name):
        path=PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
            raise ValueError(f"Unsafe manifest path: {name}")
        target=(destination/name).resolve()
        if not target.is_relative_to(destination): raise ValueError("Destination path escapes output directory")
        return target
    try:
        metadata_files={name:read(name) for name in ("dataset.json","train.csv","val.csv","test.csv")}
        metadata=json.loads(metadata_files["dataset.json"])
        if metadata.get("dataset")!="MPIIFaceGaze" or metadata.get("smoke_test_only"):
            raise ValueError("Full prepared MPIIFaceGaze data required")
        signature=hashlib.sha256(b"".join(metadata_files.values())).hexdigest()
        destination.mkdir(parents=True,exist_ok=True)
        journal=destination/"copy_progress.jsonl"
        completed=set()
        if journal.exists():
            for line in journal.read_text(encoding="utf-8").splitlines():
                try:
                    item=json.loads(line)
                    if item["signature"]==signature:completed.add(item["path"])
                except (ValueError,KeyError):pass  # Interrupted final journal line is not trusted.
        rows=[];counts={}
        for split in ("train","val","test"):
            subset=list(csv.DictReader(io.StringIO(metadata_files[f"{split}.csv"].decode("utf-8-sig"))))
            if not subset:raise ValueError(f"Empty {split} split")
            counts[split]=len(subset);rows.extend(subset)
        if len({row["path"] for row in rows})!=len(rows):raise ValueError("Duplicate image path in manifests")
        log(f"Stage 2/3: copying {len(rows):,} images from {source}; completed files will be reused",flush=True)
        started=last=time.monotonic();copied=reused=0
        with journal.open("a",encoding="utf-8") as progress:
            for i,row in enumerate(rows,1):
                name=row["path"];target=safe_path(name)
                if name in completed and target.is_file():
                    reused+=1
                else:
                    if archive:
                        entry=archive.getinfo(name)
                        if (entry.external_attr>>16)&0o170000==0o120000:raise ValueError("Symlink in data ZIP")
                        size=entry.file_size
                    else:size=(source/name).stat().st_size
                    if target.is_file() and target.stat().st_size==size:
                        reused+=1
                    else:
                        target.parent.mkdir(parents=True,exist_ok=True)
                        temporary=target.with_name(target.name+".part")
                        with (archive.open(name) if archive else (source/name).open("rb")) as reader, temporary.open("wb") as writer:
                            shutil.copyfileobj(reader,writer,1024*1024)
                        if temporary.stat().st_size!=size:raise ValueError(f"Incomplete copy: {name}")
                        temporary.replace(target);copied+=1
                    progress.write(json.dumps(dict(signature=signature,path=name))+"\n")
                now=time.monotonic()
                if i%250==0 or now-last>=2 or i==len(rows):
                    progress.flush()
                    log(f"{i:,}/{len(rows):,} ({100*i/len(rows):.1f}%) | copied={copied:,}, reused={reused:,} | elapsed={now-started:.0f}s",flush=True)
                    last=now
        for name in ("preprocessing_report.json","SOURCE_README.txt"):
            try:metadata_files[name]=read(name)
            except (FileNotFoundError,KeyError):pass
        for name,contents in metadata_files.items():
            temporary=destination/(name+".part");temporary.write_bytes(contents);temporary.replace(destination/name)
        log("Stage 3/3: local copy finished; ready to validate manifests and subject splits",flush=True)
        return destination,counts
    finally:
        if archive:archive.close()
