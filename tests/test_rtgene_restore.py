import tempfile
from pathlib import Path
import unittest
import zipfile

from scripts.restore_rtgene_backup import ESSENTIAL, locate_backup, restore_backup


class RTGeneRestoreTests(unittest.TestCase):
    def fixture(self, root):
        src=root/'source';src.mkdir()
        for name in ESSENTIAL:
            p=src/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
        p=src/'rtgene_sessions/archive_cache/s003_glasses.tar.partial'
        p.parent.mkdir();p.write_bytes(b'partial download')
        return src

    def test_expanded_restore_discovery_and_rerun_preserve_new_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=self.fixture(root);work=root/'work'
            self.assertEqual(locate_backup(root),src)
            restore_backup(src,work)
            partial=work/'rtgene_sessions/archive_cache/s003_glasses.tar.partial'
            partial.write_bytes(b'more download progress')
            restore_backup(src,work)
            self.assertEqual(partial.read_bytes(),b'more download progress')

    def test_zip_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=self.fixture(root);archive=root/'backup.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for p in src.rglob('*'):
                    if p.is_file():z.write(p,p.relative_to(src))
            restore_backup(archive,root/'work')
            self.assertEqual((root/'work/rtgene_sessions/archive_cache/s003_glasses.tar.partial').read_bytes(),b'partial download')

    def test_conflicting_workspace_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=self.fixture(root);work=root/'work'
            conflict=work/ESSENTIAL[0];conflict.parent.mkdir(parents=True);conflict.write_text('newer')
            with self.assertRaises(ValueError):restore_backup(src,work)
            self.assertEqual(conflict.read_text(),'newer')
            self.assertFalse((work/ESSENTIAL[1]).exists())

    def test_unsafe_zip_and_overlapping_directories_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=self.fixture(root)
            with self.assertRaises(ValueError):restore_backup(src,src/'work')
            archive=root/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('../escape','bad')
            with self.assertRaises(ValueError):restore_backup(archive,root/'work')
            self.assertFalse((root/'escape').exists())


if __name__=='__main__':unittest.main()
