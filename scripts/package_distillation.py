"""Build a private Kaggle bundle including the verified frozen teacher."""
import hashlib
import json
from pathlib import Path
import zipfile
from scripts.package_mobilenet import notebook as supervised_notebook

ROOT=Path(__file__).resolve().parents[1]


def notebook():
    cells=[]
    def md(text): cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.strip().splitlines(True)))
    context='''
from pathlib import Path
import subprocess, sys
WORK=Path('/kaggle/working')
PROJECT=WORK/'eye-gaze-distillation'
SCRIPT=PROJECT/'scripts/distillation_experiment.py'
if not SCRIPT.is_file():
    raise RuntimeError('Run Setup in this runtime first. Old cell logs do not restore files.')
def step(action, *extra):
    subprocess.run([sys.executable,'-u',str(SCRIPT),action,*map(str,extra)],cwd=PROJECT,check=True)
'''
    md('''# MPIIFaceGaze: ResNet18 to MobileNetV3-Small distillation
Private inputs: **mpii-distillation-code.zip** (includes verified teacher) and **mpii-processed.zip**.
Use a new private notebook with GPU and Internet enabled. One GPU is used.
Existing supervised run and ResNet18 reference remain unchanged. No image preprocessing again.
Fresh ImageNet student, 20 epochs maximum, patience 5, batch 32, lr 1e-4, seed 42.
Loss = 0.75 label cosine + 0.25 frozen-teacher vector cosine. No temperature/logit KL loss.
Teacher is eval/no_grad and runs on train batches only; validation selects the student checkpoint.
Improvement is not guaranteed. Retain a weaker result. Test is opt-in, never used for tuning.
''')
    md('## 1. Setup and verify private bundle')
    setup=''.join(next(c for c in supervised_notebook()['cells'] if c['cell_type']=='code')['source'])
    setup=setup.replace('eye-gaze-mobilenet','eye-gaze-distillation').replace('mpii-mobilenet-code.zip','mpii-distillation-code.zip').replace('configs/mpii_mobilenet_v1.json','configs/mpii_distillation_v1.json')
    # Verify the runtime in a child too; no torch modules are retained by the notebook kernel.
    before,after=setup.split('import torch, torchvision',1)
    child="from pathlib import Path\nimport sys,json,platform,hashlib\nWORK=Path('/kaggle/working')\nPROJECT=WORK/'eye-gaze-distillation'\nmanifest=PROJECT/'package_manifest.json'\nimport torch, torchvision"+after
    code(before+'\nsubprocess.run([sys.executable,"-u","-c",'+repr(child)+'],cwd=PROJECT,check=True)\n')
    md('## 2. Reuse crops and verify the frozen teacher\nExpect train 29,980 / val 3,665 / test 2,841. This copies prepared images; it does not run MediaPipe/preprocessing.')
    code(context+'''
SOURCE_OVERRIDE=None  # Set exact prepared folder/ZIP only if discovery reports duplicates.
step('prepare', *(['--source',SOURCE_OVERRIDE] if SOURCE_OVERRIDE else []))
''')
    md('## 3. Optional restore\nFirst run: leave None and skip. After reset, attach the KD results ZIP privately and set its ZIP path or expanded folder. A supervised MobileNet backup is rejected.')
    code(context+'''
RESUME_ARCHIVE=None
if RESUME_ARCHIVE: step('restore','--archive',RESUME_ARCHIVE)
else: print('First run: no restore needed.')
''')
    md('## 4. Train the new student\nSet RUN_TRAINING=True. RESUME=True only after restoring this KD experiment. A completed/early-stopped run is preserved. Download backup after interruption before closing the session.')
    code(context+'''
RUN_TRAINING=False
RESUME=False
if RUN_TRAINING: step('train', *(['--resume'] if RESUME else []))
else: print('Training disabled. Review inputs, then set RUN_TRAINING=True.')
''')
    md('## 5. Validation comparison and inference export\nCompare to archived supervised MobileNet (8.3565 degrees validation) and ResNet18 (6.2085). Uses validation-selected best.pt, never last.pt by default. Download interim backup if pausing here.')
    code(context+"\nstep('export')\n")
    md('## 6. Optional fixed test\nRun once after validation review. Set RUN_FINAL_TEST=True. Keep the same test participants and threshold. No further training/tuning based on test outcomes. Existing verified reports are retained.')
    code(context+'''
RUN_FINAL_TEST=False
if RUN_FINAL_TEST: step('test')
else: print('Held-out test disabled. Complete validation review first.')
''')
    md('## 7. Refresh and download results\nDownload the ZIP locally before ending the runtime. It contains resumable checkpoints and reports, excludes dataset images and teacher weights. Keep the teacher/code input for resuming.')
    code(context+'''
import os
from IPython.display import FileLink, display
step('backup')
archive=WORK/'mpii-distillation-results.zip'
print('BACKUP READY:',archive,'MiB:',round(archive.stat().st_size/1024**2,2))
os.chdir(WORK)
display(FileLink(archive.name))
''')
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=cells)


def build():
    cfg=json.loads((ROOT/'configs/mpii_distillation_v1.json').read_text())
    teacher=ROOT/cfg['teacher_file']
    if hashlib.sha256(teacher.read_bytes()).hexdigest()!=cfg['distillation']['teacher_sha256']:
        raise ValueError('Teacher hash mismatch; package refused')
    nb=notebook()
    for cell in nb['cells']:
        if cell['cell_type']=='code': compile(''.join(cell['source']),'<KD notebook>','exec')
    path=ROOT/'notebooks/MPIIFaceGaze_Distillation_Kaggle.ipynb'
    path.write_text(json.dumps(nb,indent=2),encoding='utf-8')
    files=[*sorted((ROOT/'gaze').glob('*.py')),teacher,path]
    files += [ROOT/n for n in ('scripts/train.py','scripts/evaluate.py','scripts/prepare_kaggle_data.py',
        'scripts/mobilenet_experiment.py','scripts/distillation_experiment.py','scripts/package_mobilenet.py',
        'scripts/package_distillation.py','configs/mpii_distillation_v1.json','configs/mpii_mobilenet_v1.json',
        'requirements-kaggle.txt','docs/DISTILLATION_KAGGLE.md',
        'docs/results/mpii_20261202/comparison.json','docs/results/mpii_20261202/test_metrics.json',
        'docs/results/mobilenet_20261205/comparison.json','docs/results/mobilenet_20261205/test_metrics.json')]
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    output=ROOT/'dist/mpii-distillation-code.zip'
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in files: z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('package_manifest.json',json.dumps(dict(experiment=cfg['experiment'],sha256=manifest),indent=2))
    output.with_suffix('.zip.partial').replace(output)
    print(f'PRIVATE bundle (contains teacher): {output} ({output.stat().st_size:,} bytes)')
    print('Notebook:',path)
    return output


if __name__=='__main__': build()
