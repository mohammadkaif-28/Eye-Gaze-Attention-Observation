import io
import math
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import json

import numpy as np

from gaze.rtgene import parse_label, rtgene_vector, participant, validate_session_splits, RTGeneArchive
from gaze.learning import gaze_angles, vector_direction
from scripts.prepare_rtgene_collection import download_verified, completed_session


class RTGeneTests(unittest.TestCase):
    def test_label_order_and_finite_validation(self):
        row=parse_label('2, [-0.25, -0.12], [-0.4, 0.1], 1502457728.46')
        self.assertEqual(row['frame'],2)
        self.assertEqual(row['gaze_phi'],-0.4)
        self.assertEqual(row['gaze_theta'],0.1)
        for bad in ('2, [0,0], [NaN,0], 0','2, [0,0], [90,0], 0',
                    '2, [0], [0,0], 0','true, [0,0], [0,0], 0', '__import__("os")'):
            with self.assertRaises(ValueError):parse_label(bad)

    def test_upstream_drawn_endpoint_matches_project_signs(self):
        # Independent upstream projection: dx=-cos(theta)*sin(phi), dy=-sin(theta).
        for phi,theta,expected in [(0,0,'towards camera'),(.4,0,'left'),(-.4,0,'right'),(0,.4,'up'),(0,-.4,'down')]:
            vector=rtgene_vector(phi,theta)
            self.assertAlmostEqual(np.linalg.norm(vector),1)
            self.assertAlmostEqual(-vector[0],-math.cos(theta)*math.sin(phi))
            self.assertAlmostEqual(-vector[1],-math.sin(theta))
            np.testing.assert_allclose(gaze_angles(vector),[-math.degrees(phi),math.degrees(theta)],atol=1e-10)
            self.assertEqual(vector_direction(vector),expected)

    def test_repeat_participants_cannot_leak(self):
        self.assertEqual(participant('s014'),participant('s002'))
        self.assertEqual(participant('s015'),participant('s005'))
        for left,right in [('s002','s014'),('s005','s015')]:
            with self.assertRaises(ValueError):validate_session_splits(dict(train=[left],val=[right],test=['s012']))
        validate_session_splits(dict(train=['s002','s014'],val=['s005','s015'],test=['s012']))

    def archive(self,folder,extras=(),labels='2, [0,0], [0,0], 1'):
        path=Path(folder)/'sample.tar'
        with tarfile.open(path,'w') as t:
            raw=labels.encode();info=tarfile.TarInfo('s012_glasses/label_combined.txt');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
            for name,kind in extras:
                item=tarfile.TarInfo(name);item.type=kind;t.addfile(item,io.BytesIO(b''))
        return path

    def test_sparse_frames_and_read_without_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.archive(folder,labels='2, [0,0], [0,0], 1\n15, [0,0], [0,0], 2')
            with RTGeneArchive(path) as a:
                self.assertEqual([r['frame'] for r in a.labels()],[2,15])
                self.assertEqual(a.subject,'s012')
            self.assertFalse((Path(folder)/'s012_glasses').exists())

    def test_archive_paths_links_and_duplicates_rejected(self):
        for extras in [[('../bad',tarfile.REGTYPE)],[('s012_glasses/link',tarfile.SYMTYPE)],
                       [('s012_glasses/label_combined.txt',tarfile.REGTYPE)],
                       [('C:/bad',tarfile.REGTYPE)]]:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):RTGeneArchive(self.archive(folder,extras))

    def test_duplicate_label_frame_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with RTGeneArchive(self.archive(folder,labels='2, [0,0], [0,0], 1\n2, [0,0], [0,0], 2')) as a:
                with self.assertRaises(ValueError):a.labels()

    def test_download_ignored_range_restarts_instead_of_appending(self):
        raw=b'complete archive'
        class Response(io.BytesIO):
            headers={}
            def getcode(self):return 200
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'s012.tar'
            target.with_suffix('.tar.partial').write_bytes(b'partial')
            with patch('urllib.request.urlopen',return_value=Response(raw)):
                download_verified('https://example.invalid/data',target,hashlib.md5(raw).hexdigest(),attempts=1)
            self.assertEqual(target.read_bytes(),raw)

    def test_download_range_resume_and_finished_partial(self):
        raw=b'complete archive'
        class Response(io.BytesIO):
            headers={'Content-Range':f'bytes 4-{len(raw)-1}/{len(raw)}'}
            def getcode(self):return 206
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'s012.tar';part=target.with_suffix('.tar.partial')
            part.write_bytes(raw[:4])
            with patch('urllib.request.urlopen',return_value=Response(raw[4:])):
                download_verified('https://example.invalid/data',target,hashlib.md5(raw).hexdigest(),attempts=1)
            self.assertEqual(target.read_bytes(),raw)
            target.replace(part)
            with patch('urllib.request.urlopen',side_effect=AssertionError('Must reuse complete partial')):
                download_verified('https://example.invalid/data',target,hashlib.md5(raw).hexdigest(),attempts=1)

    def test_existing_wrong_checksum_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'s012.tar';target.write_bytes(b'bad')
            with self.assertRaises(ValueError):download_verified('https://example.invalid',target,'invalid',attempts=1)
            self.assertEqual(target.read_bytes(),b'bad')

    def test_session_reuse_checks_missing_images_and_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'s012';root.mkdir()
            d=dict(archive_md5='abc',face_asset_sha256='asset',sampled=False,
                   input_profile='landmarks6-face-v1',training_ready=False,session='s012',subject='s012',
                   coordinates='gaze360',image_size=128,source_variant='inpainted/face_after_inpainting',accepted=1)
            (root/'session.json').write_text(json.dumps(d))
            (root/'samples.csv').write_text('path\nimage.jpg\n')
            with self.assertRaises(ValueError):completed_session(root,'abc','asset')
            (root/'image.jpg').write_bytes(b'image')
            self.assertTrue(completed_session(root,'abc','asset'))
            with self.assertRaises(ValueError):completed_session(root,'abc','other_asset')


if __name__ == '__main__':
    unittest.main()
