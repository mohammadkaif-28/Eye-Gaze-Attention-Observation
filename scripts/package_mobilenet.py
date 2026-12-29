"""Build the explicit code-only MobileNet Kaggle package, including new source files."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    cells = []
    def md(text): cells.append(dict(cell_type='markdown', metadata={}, source=text.splitlines(True)))
    def code(text): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(True)))
    context = '''
from pathlib import Path
import json, os, subprocess, sys
WORK = Path('/kaggle/working')
PROJECT = WORK / 'eye-gaze-mobilenet'
DATA = WORK / 'mpii_full'
RUN = WORK / 'mpii_mobilenet_run'
RESULTS = WORK / 'mpii_mobilenet_results'
if not (PROJECT / 'configs/mpii_mobilenet_v1.json').is_file():
    raise RuntimeError('Run Setup first in this runtime; saved cell logs do not restore files.')
os.chdir(PROJECT)
if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
from scripts.mobilenet_experiment import spec, verify_data, select_and_export, backup, restore_run
CFG = spec()
'''
    def isolated_code(body):
        # Match training's fresh interpreter: notebook imports can be stale after setup.
        worker = context + '\nimport torch\nimport torch._utils\ntorch.set_num_threads(2)\n' + body
        code(context + '\nsubprocess.run([sys.executable, "-u", "-c", ' + repr(worker) + '], cwd=PROJECT, check=True)\n')
    md('''# MPIIFaceGaze: MobileNetV3-Small supervised experiment
Private inputs: **mpii-mobilenet-code.zip** and the existing **mpii-processed.zip**.
Use a new private notebook, GPU enabled and Internet enabled. Training uses one GPU.
No re-preprocessing, no distillation, no ResNet retraining. Test is opt-in after validation.
Run cells in order; do not use Run All until you understand the training/test switches.
After training or interruption, download the result ZIP. Runtime files are temporary.
''')
    md('## 1. Setup and verify code (no training)')
    code('''
from pathlib import Path, PurePosixPath
import hashlib, json, os, platform, shutil, subprocess, sys, zipfile
INPUT=Path('/kaggle/input'); WORK=Path('/kaggle/working')
PROJECT=WORK/'eye-gaze-mobilenet'
def one(items):
    items=list(items)
    if len(items)!=1: raise RuntimeError(f'Expected one MobileNet code input, found {items}')
    return items[0]
if not PROJECT.exists():
    markers=[]; archives=[]; queue=[(INPUT,0)]; visited=0
    while queue:
        folder,depth=queue.pop(0); visited+=1
        if visited>500: raise RuntimeError('Too many input folders; attach only this experiment inputs.')
        marker=folder/'configs/mpii_mobilenet_v1.json'
        if marker.is_file(): markers.append(marker); continue
        if (folder/'dataset.json').is_file(): continue
        for child in folder.iterdir():
            if child.name=='mpii-mobilenet-code.zip' and child.is_file(): archives.append(child)
            elif depth<6 and child.is_dir() and child.name not in {'images','.git','__pycache__','rtgene_sessions'}:
                queue.append((child,depth+1))
    if markers:
        source=one(markers).parent.parent
        shutil.copytree(source, PROJECT)
    else:
        archive=one(archives)
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(set(z.namelist())): raise RuntimeError('Duplicate code entries')
            for e in z.infolist():
                p=PurePosixPath(e.filename)
                if (p.is_absolute() or '..' in p.parts or ':' in e.filename or '\\\\' in e.filename
                    or ((e.external_attr >> 16) & 0o170000)==0o120000):
                    raise RuntimeError('Unsafe ZIP entry')
            z.extractall(PROJECT)
manifest=PROJECT/'package_manifest.json'
if not manifest.is_file(): raise RuntimeError('Incomplete setup folder; use a fresh session with the new code ZIP.')
for name, expected in json.loads(manifest.read_text())['sha256'].items():
    p=(PROJECT/name).resolve()
    if not p.is_relative_to(PROJECT.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f'Package mismatch: {name}. Use a fresh notebook with the correct bundle.')
os.chdir(PROJECT)
if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-kaggle.txt'],check=True)
import torch, torchvision
from gaze.learning import ARCHITECTURES
assert 'mobilenetv3-small-v1' in ARCHITECTURES, 'Stale imported modules: restart kernel, rerun Setup.'
assert torch.cuda.is_available(), 'Enable a GPU accelerator before training.'
env=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
         torchvision=str(torchvision.__version__),cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(0),gpu_count=torch.cuda.device_count(),
         code_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
(WORK/'environment.json').write_text(json.dumps(env,indent=2))
print(env)
''')
    md('## 2. Reuse prepared MPII data\nCopies existing crops with resume support; does not recreate crops. Expect 29,980 / 3,665 / 2,841.')
    code(context + '''
from scripts.prepare_kaggle_data import prepare_local
SOURCE_OVERRIDE=None  # Exact input folder/ZIP only when discovery reports duplicates.
prepare_local('/kaggle/input', DATA, SOURCE_OVERRIDE)
print('READY:',verify_data(DATA))
print('Fingerprint:', CFG['dataset_fingerprint'])
''')
    md('## 3. Optional restore after a runtime reset\nSkip for the first run. Attach your downloaded results ZIP as a private input and set its exact ZIP path or expanded folder containing artifact_manifest.json. Both best.pt and last.pt plus history/config are required. Differing working files are never overwritten.')
    code(context + '''
RESUME_ARCHIVE=None
if RESUME_ARCHIVE:
    print('Restored files:',restore_run(RESUME_ARCHIVE,RUN,RESULTS))
else:
    print('No restore requested. First run: continue to Training.')
''')
    md('## 4. Train on Kaggle GPU\nSet RUN_TRAINING=True. Set RESUME=True only after restoring a previous run. Fixed 20-epoch maximum, patience 5, seed 42, batch 32, lr 1e-4. A backup is attempted when training exits, including interruption after completed epochs. Download it; creating a ZIP alone is not durable storage.')
    code(context + '''
RUN_TRAINING=False
RESUME=False
if RUN_TRAINING:
    import torch
    from scripts.mobilenet_experiment import validate_checkpoint
    assert torch.cuda.is_available(), 'GPU required for this real dataset experiment.'
    print('Verified:',verify_data(DATA))
    command=[sys.executable,'-u','scripts/train.py','--data',str(DATA),'--output',str(RUN),
             '--architecture',CFG['architecture'],'--pretrained','--device','cuda']
    for option,key in [('epochs','epochs'),('batch-size','batch_size'),('lr','lr'),
                       ('patience','patience'),('seed','seed'),('threads','threads'),('workers','workers')]:
        command += ['--'+option,str(CFG[key])]
    finished=False
    if RESUME:
        prior=torch.load(RUN/'last.pt',map_location='cpu',weights_only=True)
        validate_checkpoint(prior,CFG)
        if not (RUN/'best.pt').is_file(): raise RuntimeError('Restore best.pt as well as last.pt.')
        finished=prior['epoch']>=CFG['epochs'] or prior['stale']>=CFG['patience']
        command += ['--resume',str(RUN/'last.pt')]
    try:
        if finished: print('Run already reached its stopping condition; preserving checkpoints.')
        else:
            if RUN.exists() and any(RUN.iterdir()) and not RESUME:
                raise RuntimeError('Run already exists. Restore/resume it or choose a new experiment.')
            RUN.mkdir(parents=True,exist_ok=True)
            # Keep provenance outside the run until train.py accepts its empty first-run folder.
            subprocess.run(command,check=True)
    finally:
        if (RUN/'last.pt').is_file():
            with (RUN/'environment_history.jsonl').open('a') as f:
                f.write(json.dumps(json.loads((WORK/'environment.json').read_text()))+'\\n')
            print('BACKUP:',backup(RUN,RESULTS,DATA,WORK))
else:
    print('Training disabled. Review inputs, then set RUN_TRAINING=True.')
''')
    md('## 5. Validation comparison and compact inference export\nUses validation only. No CPU speed or accuracy improvement is assumed.')
    isolated_code('''
print(json.dumps(select_and_export(RUN,RESULTS),indent=2))
print('BACKUP:',backup(RUN,RESULTS,DATA,WORK))
''')
    md('## 6. Optional frozen test\nRun once after accepting the validation-selected checkpoint. Do not change settings based on test results. The fixed student experiment is compared with archived ResNet18; a weaker result must also be retained.')
    test_worker = context + '''
import torch
import torch._utils
torch.set_num_threads(2)
RUN_FINAL_TEST=False
if RUN_FINAL_TEST:
    verify_data(DATA)
    select_and_export(RUN,RESULTS)
    report=RESULTS/'test_metrics.json'
    if report.exists():
        print('Existing verified test report retained; no repeat scoring.')
    else:
        subprocess.run([sys.executable,'scripts/evaluate.py','--data',str(DATA),
            '--checkpoint',str(RESULTS/'mpii_mobilenet_inference.pt'),'--output',str(report),
            '--device','cuda','--threshold',str(CFG['direction_threshold_deg'])],check=True)
    print(json.dumps(select_and_export(RUN,RESULTS),indent=2))
    print('BACKUP:',backup(RUN,RESULTS,DATA,WORK))
else:
    print('Held-out test disabled. Complete validation review first.')
'''
    # Keep the opt-in switch visible in the notebook, outside the child source.
    test_worker = test_worker.replace('RUN_FINAL_TEST=False', 'RUN_FINAL_TEST=True')
    code(context + '\nRUN_FINAL_TEST=False\nif RUN_FINAL_TEST:\n    subprocess.run([sys.executable, "-u", "-c", ' + repr(test_worker) + '], cwd=PROJECT, check=True)\nelse:\n    print("Held-out test disabled. Complete validation review first.")\n')
    md('## 7. Download / refresh backup\nRun after training has stopped, also before ending the runtime. Keep the ZIP private. It contains resumable checkpoints, compact inference export (when created), history, comparison/test reports when available, manifests and environment. It excludes images. Download and verify it on your laptop before closing the session.')
    code(context + '''
from IPython.display import FileLink, display
artifact=backup(RUN,RESULTS,DATA,WORK)
print('BACKUP READY:',artifact, 'MiB:',round(artifact.stat().st_size/1024**2,2))
os.chdir(WORK)
display(FileLink(artifact.name))
''')
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')), cells=cells)


def build():
    nb = notebook()
    for cell in nb['cells']:
        if cell['cell_type']=='code': compile(''.join(cell['source']), '<notebook>', 'exec')
    path = ROOT/'notebooks/MPIIFaceGaze_MobileNet_Kaggle.ipynb'
    path.write_text(json.dumps(nb,indent=2),encoding='utf-8')
    files = [*sorted((ROOT/'gaze').glob('*.py'))]
    files += [ROOT/n for n in ('scripts/train.py','scripts/evaluate.py','scripts/prepare_kaggle_data.py',
        'scripts/mobilenet_experiment.py','scripts/benchmark_cpu.py','scripts/package_mobilenet.py',
        'configs/mpii_mobilenet_v1.json','configs/cpu_baseline_v1.json','configs/mpii_subject_split.json',
        'requirements-kaggle.txt','docs/MOBILENET_KAGGLE.md',
        'docs/results/mpii_20261202/comparison.json','docs/results/mpii_20261202/test_metrics.json')]
    files.append(path)
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    output=ROOT/'dist/mpii-mobilenet-code.zip'
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in files: z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('package_manifest.json',json.dumps(dict(experiment='mpii-mobilenet-supervised-v1',sha256=manifest),indent=2))
    output.with_suffix('.zip.partial').replace(output)
    print(f'Created {output} ({output.stat().st_size:,} bytes)')
    print(f'Notebook: {path}')
    return output


if __name__=='__main__': build()
