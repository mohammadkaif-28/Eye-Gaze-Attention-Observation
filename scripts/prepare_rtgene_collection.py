"""Download/check/process RT-GENE archives one at a time; never starts training."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaze.rtgene import participant
from scripts.preprocess_rtgene_session import checksum, prepare


def download_verified(url, destination, expected_md5, attempts=3):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file():
        if checksum(destination,'md5')==expected_md5:
            return
        raise ValueError(f'Existing download has wrong checksum; preserve or rename it: {destination}')
    temporary=destination.with_suffix(destination.suffix+'.partial')
    if temporary.is_file() and checksum(temporary,'md5')==expected_md5:
        temporary.replace(destination)
        return
    for attempt in range(attempts):
        try:
            offset=temporary.stat().st_size if temporary.exists() else 0
            request=urllib.request.Request(url,headers={'User-Agent':'EyeGazeResearch/1.0'})
            if offset:request.add_header('Range',f'bytes={offset}-')
            with urllib.request.urlopen(request,timeout=90) as response:
                status=response.getcode()
                if status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected resume offset from download server')
                    mode='ab' if offset else 'wb'
                elif status==200:
                    mode='wb' # Server ignored Range: replace the partial copy, never append.
                else:
                    raise ValueError(f'Unexpected download status: {status}')
                with temporary.open(mode) as output:
                    copied=0
                    while block:=response.read(1024*1024):
                        output.write(block);copied+=len(block)
                        if copied//(256*1024*1024)!=(copied-len(block))//(256*1024*1024):
                            print(f'{destination.name}: {output.tell()/1024**3:.2f} GiB downloaded',flush=True)
            if checksum(temporary,'md5')!=expected_md5:
                # This function owns the temporary file, not the source dataset.
                temporary.unlink()
                raise ValueError('Downloaded checksum mismatch; retrying cleanly')
            temporary.replace(destination)
            return
        except (OSError, ValueError) as exc:
            if attempt+1==attempts:raise
            print(f'Download attempt {attempt+1} failed ({type(exc).__name__}); retrying.',flush=True)
            time.sleep(2)


def completed_session(path, expected_md5, model_hash):
    path=Path(path)
    marker=path/'session.json'
    if not marker.exists():return False
    d=json.loads(marker.read_text())
    if (d.get('archive_md5')!=expected_md5 or d.get('face_asset_sha256')!=model_hash or
        d.get('sampled') or d.get('input_profile')!='landmarks6-face-v1' or d.get('training_ready') is not False or
        d.get('session')!=path.name or d.get('subject')!=participant(path.name) or
        d.get('coordinates')!='gaze360' or d.get('image_size')!=128 or
        d.get('source_variant')!='inpainted/face_after_inpainting'):
        raise ValueError(f'Existing session has a different/incomplete preparation contract: {path}')
    with (path/'samples.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows or len(rows)!=d['accepted']:
        raise ValueError(f'Existing session manifest count mismatch: {path}')
    for row in rows:
        image=(path/row['path']).resolve()
        if not image.is_relative_to(path.resolve()) or not image.is_file() or image.stat().st_size==0:
            raise ValueError(f'Existing session contains missing/unsafe image paths: {path}')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--license',dest='license_file',required=True)
    p.add_argument('--sessions',nargs='+',help='Default: all 17 labelled sessions')
    p.add_argument('--download',action='store_true',help='Explicitly authorize downloads from official Zenodo')
    args=p.parse_args()
    if not args.download:raise ValueError('Review storage/network needs, then explicitly pass --download')
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    cache=root/'archive_cache';cache.mkdir(exist_ok=True)
    manifest=json.loads((Path(__file__).resolve().parents[1]/'configs/rtgene_archives.json').read_text())
    sessions=args.sessions or list(manifest['labelled_archive_md5'])
    if len(set(sessions))!=len(sessions):raise ValueError('Duplicate requested session')
    for session in sessions:participant(session)
    if checksum(args.license_file,'md5')!=manifest['license_md5']:raise ValueError('License checksum mismatch')
    model_hash=checksum(args.model,'sha256')
    summaries=[]
    for session in sessions:
        target=root/session;md5=manifest['labelled_archive_md5'][session]
        if completed_session(target,md5,model_hash):
            print(f'{session}: completed session reused',flush=True)
        else:
            if target.exists() and any(target.iterdir()):
                raise ValueError(f'Incomplete preparation folder preserved: {target}. Move it aside before retrying this session.')
            if shutil.disk_usage(root).free<8*1024**3:
                raise ValueError('Need at least 8 GiB free for the next archive and processing; save outputs before freeing space')
            archive=cache/f'{session}_glasses.tar'
            url=f'https://zenodo.org/records/2529036/files/{session}_glasses.tar?download=1'
            print(f'{session}: downloading/verifying official archive',flush=True)
            download_verified(url,archive,md5)
            prepare(archive,target,args.model,args.license_file)
            if not completed_session(target,md5,model_hash):raise RuntimeError('Session completion failed')
            # Only this script's named archive cache file; user Downloads are untouched.
            if archive.resolve().parent!=cache.resolve():raise ValueError('Invalid cache location')
            archive.unlink()
        summary=json.loads((target/'session.json').read_text())
        summaries.append({k:summary[k] for k in ('session','subject','annotation_rows','accepted','rejected')})
        (root/'collection_progress.json').write_text(json.dumps(dict(completed=summaries,training_ready=False),indent=2))
    print(json.dumps(dict(completed=summaries,training_ready=False,
                         next='Review filtering and assemble participant-disjoint splits before training'),indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:sys.exit(f'RT-GENE collection preparation failed: {exc}')
