"""RT-GENE label and identity contract; does not change the frozen MPII model.

References: Zenodo 2529036; upstream v5.0.0 rtgene_dataset.py and
gaze_tools.get_endpoint. Labels are [phi, theta] in radians. Upstream positive
phi points image-left (its drawn endpoint has negative image-x displacement).
"""
import json
import math
import re
from pathlib import PurePosixPath
from tarfile import open as open_tar


def participant(session):
    if not re.fullmatch(r"s(?:00\d|01[0-6])", session):
        raise ValueError(f"Unknown RT-GENE session: {session}")
    return {"s014": "s002", "s015": "s005"}.get(session, session)


def validate_session_splits(config):
    sessions, identities = {}, {}
    for split in ("train", "val", "test"):
        if not config.get(split):
            raise ValueError(f"Empty session list: {split}")
        for session in config[split]:
            subject = participant(session)
            if session in sessions or (subject in identities and identities[subject] != split):
                raise ValueError(f"Duplicate session or participant leakage: {session}")
            sessions[session] = split
            identities[subject] = split
    return sessions


def parse_label(line):
    if len(line) > 4096:
        raise ValueError("Oversized label")
    try:
        frame, head, gaze, timestamp = json.loads("[" + line.strip() + "]")
        if type(frame) is not int or frame < 0:
            raise ValueError("Invalid frame number")
        if not isinstance(head, list) or not isinstance(gaze, list) or len(head) != 2 or len(gaze) != 2:
            raise ValueError("Expected head/gaze phi-theta pairs")
        values = head + gaze + [timestamp]
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
            raise ValueError("Expected finite numeric labels")
        rtgene_vector(*gaze)
        return dict(frame=frame, head_phi=head[0], head_theta=head[1],
                    gaze_phi=gaze[0], gaze_theta=gaze[1], timestamp=timestamp)
    except (TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid RT-GENE label: {exc}") from exc


def rtgene_vector(phi, theta):
    if not all(math.isfinite(v) for v in (phi, theta)) or abs(phi) > math.pi or abs(theta) > math.pi/2:
        raise ValueError("Gaze labels must be phi/theta radians in their spherical ranges")
    # Canonical project x=image-left, y=up, z=away. Neutral gaze faces camera.
    return (math.cos(theta)*math.sin(phi), math.sin(theta), -math.cos(theta)*math.cos(phi))


class RTGeneArchive:
    """Read regular members directly; never extract untrusted archive paths."""
    def __init__(self, path):
        self.tar = open_tar(path, "r:*")
        try:
            self.members = {}
            for item in self.tar:
                name = item.name
                p = PurePosixPath(name)
                if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
                    raise ValueError("Unsafe archive path")
                if not (item.isfile() or item.isdir()):
                    raise ValueError("Archive contains a link or unsupported member")
                if item.isfile():
                    if name in self.members:
                        raise ValueError("Duplicate archive member")
                    if item.size > 32 * 1024 * 1024:
                        raise ValueError("Oversized archive member")
                    self.members[name] = item
            roots = [n.split('/')[0] for n in self.members
                     if re.fullmatch(r"s\d{3}_glasses/label_combined\.txt", n)]
            if len(roots) != 1:
                raise ValueError("Expected one labelled sNNN_glasses archive")
            self.prefix = roots[0]
            self.session = self.prefix[:4]
            self.subject = participant(self.session)
        except Exception:
            self.close()
            raise

    def read(self, relative):
        name = f"{self.prefix}/{relative}"
        if name not in self.members:
            raise FileNotFoundError(name)
        with self.tar.extractfile(self.members[name]) as file:
            return file.read()

    def labels(self):
        entries = [parse_label(line) for line in self.read('label_combined.txt').decode('utf-8-sig').splitlines() if line.strip()]
        ids = [entry['frame'] for entry in entries]
        if not entries or len(set(ids)) != len(ids):
            raise ValueError("Empty labels or duplicate frame IDs")
        return entries

    def close(self):
        self.tar.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
