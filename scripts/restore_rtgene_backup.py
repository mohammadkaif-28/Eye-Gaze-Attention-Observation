"""Restore a private RT-GENE backup without overwriting existing working files."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOTS = ('eye-gaze-rtgene', 'rtgene_sessions')
ESSENTIAL = ('eye-gaze-rtgene/scripts/prepare_rtgene_collection.py',
             'eye-gaze-rtgene/configs/rtgene_archives.json',
             'rtgene_sessions/s012/session.json')


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024*1024), b''):
        h.update(block)
    return h.hexdigest()


def locate_backup(input_root):
    root = Path(input_root)
    expanded = sorted({p.parent.parent.parent for p in root.rglob('prepare_rtgene_collection.py')
                       if p.parent.parent.name == 'eye-gaze-rtgene'
                       and (p.parent.parent.parent/'rtgene_sessions').is_dir()})
    archives = sorted(root.rglob('rtgene-resume-*.zip'))
    # Both forms may be mounted. An explicit path avoids choosing between snapshots.
    candidates = expanded + archives
    if len(candidates) != 1:
        raise ValueError(f'Expected one resume backup, found {len(candidates)}: {candidates}. Set BACKUP explicitly.')
    return candidates[0]


def restore_backup(source, work):
    source, work = Path(source).resolve(), Path(work).resolve()
    if source == work or source.is_relative_to(work) or work.is_relative_to(source):
        raise ValueError('Source backup and working output must be separate directories')
    work.mkdir(parents=True, exist_ok=True)
    marker = work/'rtgene_restore_complete.json'
    if marker.is_file():
        if not all((work/name).is_file() for name in ESSENTIAL):
            raise ValueError('Restore marker exists but required working files are missing')
        print('Existing restored workspace retained; no backup files were recopied.', flush=True)
        return json.loads(marker.read_text())
    with ExitStack() as stack:
        entries = {}
        if source.is_file():
            archive = stack.enter_context(zipfile.ZipFile(source))
            for info in archive.infolist():
                name = info.filename
                path = PurePosixPath(name)
                if (not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name
                        or ':' in name or path.parts[0] not in ROOTS
                        or ((info.external_attr >> 16) & 0o170000) == 0o120000):
                    raise ValueError('Unsafe or unexpected ZIP member')
                if info.is_dir():
                    continue
                if name in entries:
                    raise ValueError('Duplicate ZIP member')
                entries[name] = (info.file_size, lambda info=info: archive.open(info))
        elif source.is_dir():
            for top in ROOTS:
                if (source/top).is_symlink():
                    raise ValueError('Backup root is a symlink')
                for path in (source/top).rglob('*'):
                    if path.is_symlink() or not path.resolve().is_relative_to(source):
                        raise ValueError('Unsafe expanded backup member')
                    if path.is_file():
                        entries[path.relative_to(source).as_posix()] = (path.stat().st_size, lambda path=path: path.open('rb'))
        else:
            raise FileNotFoundError(source)
        if not all(name in entries for name in ESSENTIAL):
            raise ValueError('Backup is missing required code or session files')
        missing = []
        # Check all conflicts before copying. Never roll back newer session/download progress.
        for name, (size, opener) in entries.items():
            target = work/name
            if not target.resolve().is_relative_to(work) or target.is_symlink():
                raise ValueError('Unsafe output path')
            if target.exists():
                if not target.is_file() or target.stat().st_size != size:
                    raise ValueError(f'Existing working file differs; preserved: {target}. Use a fresh notebook session.')
                with opener() as src, target.open('rb') as dst:
                    if digest(src) != digest(dst):
                        raise ValueError(f'Existing working file differs; preserved: {target}. Use a fresh notebook session.')
            else:
                missing.append(name)
        needed = sum(entries[name][0] for name in missing)
        if shutil.disk_usage(work).free < needed + 512*1024**2:
            raise ValueError('Insufficient disk space to restore this backup')
        for i, name in enumerate(missing, 1):
            target = work/name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.restoring')
            if temporary.is_symlink():
                raise ValueError('Unsafe temporary output path')
            with entries[name][1]() as src, temporary.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
            if temporary.stat().st_size != entries[name][0]:
                raise ValueError('Restored size mismatch')
            temporary.replace(target)
            if i % 2000 == 0:
                print(f'{i}/{len(missing)} files restored', flush=True)
        result = dict(backup=str(source),files=len(entries),copied=len(missing),already_identical=len(entries)-len(missing))
        temporary = marker.with_suffix('.json.partial')
        temporary.write_text(json.dumps(result,indent=2))
        temporary.replace(marker)
        print('BACKUP RESTORED:',result,flush=True)
        return result
