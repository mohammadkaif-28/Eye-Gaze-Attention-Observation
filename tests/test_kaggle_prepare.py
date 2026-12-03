import csv
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from scripts.prepare_kaggle_data import discover_prepared,prepare_local


def fixture(root):
    source=root/"input/datasets/owner/mpii"
    source.mkdir(parents=True)
    (source/"dataset.json").write_text(json.dumps(dict(dataset="MPIIFaceGaze",smoke_test_only=False)))
    for split in ("train","val","test"):
        image=source/f"images/{split}/one.jpg";image.parent.mkdir(parents=True);image.write_bytes(b"complete-image")
        (source/f"{split}.csv").write_text(f"path\nimages/{split}/one.jpg\n")
    return source


class PrepareKaggleTests(unittest.TestCase):
    def test_discovery_does_not_scan_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=fixture(root);visited=[]
            found=discover_prepared(root/"input",log=lambda message,**kw:visited.append(message))
            self.assertEqual(found,source)
            self.assertFalse(any("images" in message for message in visited))

    def test_partial_copy_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=fixture(root);target=root/"working"
            path=target/"images/train/one.jpg";path.parent.mkdir(parents=True);path.write_bytes(b"partial")
            messages=[];log=lambda message,**kw:messages.append(message)
            output,counts=prepare_local(root/"input",target,log=log)
            self.assertEqual(path.read_bytes(),b"complete-image")
            self.assertEqual(counts,dict(train=1,val=1,test=1))
            prepare_local(root/"input",target,log=log)
            self.assertTrue(any("reused=3" in message for message in messages))

    def test_zip_and_unsafe_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=fixture(root);archive=root/"mpii-processed.zip"
            with ZipFile(archive,"w") as z:
                for file in source.rglob("*"):
                    if file.is_file():z.write(file,file.relative_to(source))
            prepare_local(root/"input",root/"zip-output",archive,log=lambda *a,**kw:None)
            (source/"train.csv").write_text("path\n../outside.jpg\n")
            with self.assertRaises(ValueError):prepare_local(root/"input",root/"bad-output",source,log=lambda *a,**kw:None)
