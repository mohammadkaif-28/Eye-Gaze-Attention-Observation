# Paste this entire cell into Kaggle; it does not download or train anything.
from pathlib import Path
import json
import sys

WORK = Path('/kaggle/working')
PROJECT = WORK / 'eye-gaze-rtgene'
SESSIONS_ROOT = WORK / 'rtgene_sessions'
MODEL = PROJECT / 'models/face_landmarker.task'

required = [PROJECT / 'configs/rtgene_archives.json',
            PROJECT / 'scripts/prepare_rtgene_collection.py', MODEL]
if not SESSIONS_ROOT.is_dir() or not all(p.is_file() for p in required):
    raise RuntimeError(
        'Project/data files are missing from /kaggle/working. '
        'Run the resume notebook Restore Backup cell first; do not restart downloads.'
    )

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.preprocess_rtgene_session import checksum
from scripts.prepare_rtgene_collection import completed_session

manifest = json.loads((PROJECT / 'configs/rtgene_archives.json').read_text())
model_hash = checksum(MODEL, 'sha256')
rows, pending = [], []

for session, expected_md5 in manifest['labelled_archive_md5'].items():
    folder = SESSIONS_ROOT / session
    if not (folder / 'session.json').is_file():
        pending.append(session)
        continue
    if not completed_session(folder, expected_md5, model_hash):
        raise RuntimeError(f'{session}: completion validation failed')
    report = json.loads((folder / 'session.json').read_text())
    rows.append({key: report[key] for key in
                 ['session', 'subject', 'annotation_rows', 'accepted', 'rejected']})

summary = dict(
    completed_sessions=len(rows),
    expected_sessions=len(manifest['labelled_archive_md5']),
    accepted_total=sum(row['accepted'] for row in rows),
    pending_sessions=pending,
    sessions=rows,
    training_ready=False,
)
destination = WORK / 'rtgene_preparation_summary.json'
destination.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print('Saved:', destination)
