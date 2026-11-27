import csv
import math
import sys
import time
from pathlib import Path
from statistics import median

import cv2
import torch
from PIL import Image

project = Path.home() / "Desktop" / "Eye-Gaze-Attention-Observation"
sys.path.insert(0, str(project))
from gaze.learning import TRANSFORM, load_checkpoint

def main():
    checkpoint = project / "models" / "columbia_eye_best.pt"
    model, _ = load_checkpoint(checkpoint)
    model.eval()
    torch.set_num_threads(2)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Camera 0 unavailable. Close other camera apps and retry.")
    prompts = ["CALIBRATE CENTER"] + ["CENTER", "UP", "CENTER", "DOWN"] * 5
    reference = None
    records = []
    start = None
    index = 0
    samples = []
    try:
        while index < len(prompts):
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5)
            pitch = None
            if len(faces) == 1:
                x, y, w, h = faces[0]
                crop = frame[int(y+.22*h):int(y+.53*h), int(x+.06*w):int(x+.94*w)]
                crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
                cv2.imshow("Model input - eye crop", crop)
                rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                with torch.inference_mode():
                    vx, vy, vz = model(TRANSFORM(rgb).unsqueeze(0))[0].tolist()
                pitch = math.degrees(math.atan2(vy, math.hypot(vx, vz)))
            prompt = prompts[index]
            status = "Press SPACE when ready"
            if pitch is None:
                start = None
                samples.clear()
                status = "Show one face, then SPACE"
            elif start is not None:
                samples.append(pitch)
                remaining = (3 if index == 0 else 2) - (time.monotonic() - start)
                status = f"Hold {max(0, remaining):.1f}s"
                if remaining <= 0:
                    value = median(samples)
                    if index == 0:
                        reference = value
                    else:
                        records.append(((index-1)//4+1, prompt, round(value-reference, 3)))
                    print(prompt, "relative pitch:", round(value-reference, 2), flush=True)
                    index += 1
                    start = None
                    samples.clear()
            lines = [prompt, status, "Q to exit"]
            if reference is not None and pitch is not None:
                lines.append(f"Relative pitch {pitch-reference:+.2f} deg")
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (12, 30+i*30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
            cv2.imshow("Eye calibration", frame)
            key = cv2.waitKey(1) & 255
            if key == ord("q"):
                break
            if key == 32 and pitch is not None and start is None:
                start = time.monotonic()
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if records:
            folder = project / "sessions"
            folder.mkdir(exist_ok=True)
            dest = folder / time.strftime("eye_pitch_%Y%m%d_%H%M%S.csv")
            with dest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["round", "target", "relative_pitch_deg"])
                writer.writerows(records)
            print("Saved:", dest)

if __name__ == "__main__":
    main()
