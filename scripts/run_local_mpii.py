"""Open the observation GUI with the verified MPII model selected; camera stays off."""
import argparse
from pathlib import Path
import sys


def main():
    package=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root",default=str(package),help="Existing project for face asset and session storage; uses this launcher's bundled application code")
    parser.add_argument("--checkpoint",default=str(package/"models/mpii_resnet18.pt"))
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--threshold",type=float,default=15)
    parser.add_argument("--eye-visibility",choices=["conservative-v1","trained-aperture-v1-experimental"],default="conservative-v1")
    args=parser.parse_args()
    root=Path(args.app_root).resolve();checkpoint=Path(args.checkpoint).resolve()
    if not (root/"models/face_landmarker.task").is_file():
        raise ValueError("Face asset missing; pass --app-root pointing to your existing Desktop project")
    if not checkpoint.is_file():raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    if args.threads<1:raise ValueError("threads must be positive")
    if not .1<=args.threshold<=45:raise ValueError("threshold must be between 0.1 and 45 degrees")
    # Use the maintained code beside this launcher even when assets/sessions
    # are in the original Desktop project. This keeps fixes active without
    # replacing the user's Desktop source files.
    sys.path.insert(0,str(package))
    import torch
    torch.set_num_threads(args.threads)
    from PySide6.QtWidgets import QApplication
    from gaze.ui import Window
    app=QApplication.instance() or QApplication([]);app.setStyle("Fusion")
    window=Window(root)
    window.checkpoint.setText(str(checkpoint))
    window.crop_profile.setCurrentIndex(0)
    window.set_thresholds(args.threshold, args.threshold)
    window.eye_visibility.setCurrentIndex(window.eye_visibility.findData(args.eye_visibility))
    window.show()
    app.exec()


if __name__=="__main__":
    try:main()
    except Exception as exc:sys.exit(f"MPII launch failed: {exc}")
