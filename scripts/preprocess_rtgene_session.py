"""Verify and prepare one RT-GENE session; no random split and no model training.

Session outputs are staging data, NOT a completed train/validation/test dataset.
Use the same six-landmark crop as the application on inpainted, unrotated images.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaze.preprocessing import crop_input
from gaze.rtgene import RTGeneArchive, rtgene_vector


def checksum(path, algorithm):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


class Landmarks:
    def __init__(self, model):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
        self.mp = mp
        self.detector = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model), delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.IMAGE, num_faces=2,
            min_face_detection_confidence=.65, min_face_presence_confidence=.65,
            min_tracking_confidence=.65))

    def __call__(self, bgr):
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if len(result.face_landmarks) != 1:
            raise ValueError('Expected exactly one face')
        h, w = bgr.shape[:2]
        pts = result.face_landmarks[0]
        return np.array([[pts[i].x*w, pts[i].y*h] for i in (33,133,362,263,61,291)])

    def close(self):
        self.detector.close()


def prepare(archive, output, model, license_file, limit=0, detector_factory=Landmarks):
    output, model = Path(output).resolve(), Path(model).resolve()
    if limit < 0:
        raise ValueError('limit cannot be negative')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Use a new/empty output folder; previous results are preserved')
    if not model.is_file():
        raise FileNotFoundError('Face-landmarker asset missing')
    manifest = json.loads((Path(__file__).resolve().parents[1]/'configs/rtgene_archives.json').read_text())
    if checksum(license_file, 'md5') != manifest['license_md5']:
        raise ValueError('License checksum does not match the official RT-GENE file')
    archive_md5 = checksum(archive, 'md5')
    with RTGeneArchive(archive) as source:
        if archive_md5 != manifest['labelled_archive_md5'][source.session]:
            raise ValueError('Archive checksum differs from official manifest; retry download')
        labels = source.labels()
        # Resolve all declared filenames before processing, including sparse frame IDs.
        filenames = {entry['frame']: f"inpainted/face_after_inpainting/{entry['frame']:06d}.png" for entry in labels}
        missing = [name for name in filenames.values() if f'{source.prefix}/{name}' not in source.members]
        if missing:
            raise ValueError(f'{len(missing)} labelled source images are missing')
        selected = labels if not limit else [labels[i] for i in np.linspace(0,len(labels)-1,min(limit,len(labels)),dtype=int)]
        output.mkdir(parents=True, exist_ok=True)
        (output/'images'/source.session).mkdir(parents=True, exist_ok=True)
        (output/'LICENSE.txt').write_bytes(Path(license_file).read_bytes())
        detector = detector_factory(model)
        rows, examples = [], []
        rejected, dimensions = Counter(), Counter()
        try:
            for index, label in enumerate(selected, 1):
                try:
                    raw = source.read(filenames[label['frame']])
                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError('Cannot decode source image')
                    dimensions[f'{image.shape[1]}x{image.shape[0]}'] += 1
                    vector = rtgene_vector(label['gaze_phi'], label['gaze_theta'])
                    if vector[2] >= 0:
                        raise ValueError('Gaze outside frontal hemisphere')
                    points = detector(image)
                    crop = crop_input(image, 'landmarks6-face-v1', landmarks=points)
                    name = f"images/{source.session}/{label['frame']:06d}.jpg"
                    if not cv2.imwrite(str(output/name), crop, [cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise OSError('Cannot write prepared crop')
                    rows.append(dict(path=name,x=vector[0],y=vector[1],z=vector[2],
                                     subject=source.subject,recording=source.session,identity=source.subject,
                                     frame=label['frame'],source=f'{source.prefix}/{filenames[label["frame"]]}',
                                     source_sha256=hashlib.sha256(raw).hexdigest(),
                                     gaze_phi_rad=label['gaze_phi'],gaze_theta_rad=label['gaze_theta'],
                                     head_phi_rad=label['head_phi'],head_theta_rad=label['head_theta']))
                except (ValueError, cv2.error) as exc:
                    rejected[str(exc)] += 1
                    if len(examples) < 100:
                        examples.append(dict(frame=label['frame'],reason=str(exc)))
                if index % 200 == 0 or index == len(selected):
                    print(f'{source.session}: {index}/{len(selected)} checked; {len(rows)} accepted',flush=True)
        finally:
            detector.close()
        report = dict(dataset='RT-GENE',session=source.session,subject=source.subject,
                      annotation_rows=len(labels),attempted=len(selected),accepted=len(rows),
                      rejected=sum(rejected.values()),rejection_reasons=dict(rejected),rejection_examples=examples,
                      source_dimensions=dict(dimensions),archive_md5=archive_md5,
                      face_asset_sha256=checksum(model,'sha256'),input_profile='landmarks6-face-v1',
                      source_variant='inpainted/face_after_inpainting',coordinates='gaze360',image_size=128,
                      label_conversion='[phi,theta] radians -> [cos(theta)*sin(phi), sin(theta), -cos(theta)*cos(phi)]',
                      detector_mode='MediaPipe IMAGE; same six landmark indices and crop geometry as GUI; no temporal tracking',
                      normalization='Axis-aligned crop, INTER_AREA 128x128, JPEG quality 95; RGB/ImageNet normalization in training loader',
                      sampled=bool(limit),training_ready=False,accuracy=None,
                      limitations='Single-session staging only; no split or dataset.json completion marker. Inpainting artifacts and crop filtering can bias coverage; not official RT-GENE preprocessing or benchmark.')
        (output/'preprocessing_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        if not rows:
            raise ValueError('No usable crops; inspect preprocessing_report.json')
        with (output/'samples.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        # Session completion only. Training requires separate disjoint split assembly.
        (output/'session.json').write_text(json.dumps({k:v for k,v in report.items() if k!='rejection_examples'},indent=2)+'\n',encoding='utf-8')
        return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True)
    p.add_argument('--license',required=True,dest='license_file')
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--limit',type=int,default=0,help='Evenly sampled pipeline check only; 0 processes this full session')
    args=p.parse_args()
    try:
        report=prepare(**vars(args))
        print(json.dumps({k:v for k,v in report.items() if k!='rejection_examples'},indent=2))
    except Exception as exc:
        sys.exit(f'RT-GENE preparation failed: {exc}')
