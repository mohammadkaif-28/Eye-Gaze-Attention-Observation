"""Small single-frame baseline; not the original temporal Gaze360 architecture."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v3_small, MobileNet_V3_Small_Weights
from .preprocessing import PROFILES, crop_input

IMAGE_SIZE = 128
ARCHITECTURES = ("gazenet-v1", "resnet18-v1", "mobilenetv3-small-v1")
TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(), transforms.Normalize([.485,.456,.406], [.229,.224,.225])])


class GazeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (24, 48, 96, 128):
            layers += [nn.Conv2d(channels, width, 3, stride=2, padding=1),
                       nn.GroupNorm(8, width), nn.ReLU()]
            channels = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(128, 3))

    def forward(self, x):
        return nn.functional.normalize(self.head(self.features(x)), dim=-1, eps=1e-6)


def angular_error(prediction, target):
    dot = (prediction * target).sum(-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(dot))


class ResNetGaze(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 3)

    def forward(self, x):
        return nn.functional.normalize(self.backbone(x), dim=-1, eps=1e-6)


class MobileNetSmallGaze(nn.Module):
    """Retain MobileNetV3-Small's features/hidden classifier; regress a unit vector."""
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.classifier[-1] = nn.Linear(self.backbone.classifier[-1].in_features, 3)

    def forward(self, x):
        return nn.functional.normalize(self.backbone(x), dim=-1, eps=1e-6)


def build_model(architecture="gazenet-v1", pretrained=False):
    if architecture == "gazenet-v1":
        if pretrained:
            raise ValueError("ImageNet initialization is not supported for gazenet-v1")
        return GazeNet()
    if architecture == "resnet18-v1":
        return ResNetGaze(pretrained)
    if architecture == "mobilenetv3-small-v1":
        return MobileNetSmallGaze(pretrained)
    raise ValueError(f"Unsupported architecture: {architecture}")


def gaze_angles(vector):
    x, y, z = np.asarray(vector, dtype=float)
    if not np.isfinite([x,y,z]).all() or np.linalg.norm([x,y,z]) < 1e-6:
        raise ValueError("Nonfinite/zero gaze vector")
    return math.degrees(math.atan2(-x, -z)), math.degrees(math.atan2(y, math.hypot(x,z)))


def calibrated_direction(yaw, pitch, threshold=15, vertical_threshold=None):
    """Positive yaw points right, positive pitch up. Compare only eligible axes."""
    vertical = threshold if vertical_threshold is None else vertical_threshold
    if not np.isfinite([yaw, pitch, threshold, vertical]).all() or min(threshold, vertical) <= 0:
        raise ValueError("Finite angles and positive thresholds required")
    horizontal_hit = abs(yaw) >= threshold
    vertical_hit = abs(pitch) >= vertical
    if not horizontal_hit and not vertical_hit:
        return "towards camera"
    if horizontal_hit and (not vertical_hit or abs(yaw) >= abs(pitch)):
        return "right" if yaw > 0 else "left"
    return "up" if pitch > 0 else "down"


def vector_direction(vector, threshold=15, vertical_threshold=None):
    x, y, z = map(float, vector)
    norm = math.sqrt(x*x+y*y+z*z)
    if not math.isfinite(norm) or norm < 1e-6:
        return "indeterminate"
    # Gaze360: x left, y up, z away, all in the camera/viewer's frame.
    yaw = math.degrees(math.atan2(-x, -z))
    pitch = math.degrees(math.atan2(-y, math.hypot(x,z)))
    if z >= 0 or abs(yaw) > 60 or abs(pitch) > 50:
        return "indeterminate"
    return calibrated_direction(yaw, -pitch, threshold, vertical_threshold)


def load_checkpoint(path):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if data.get("architecture") not in ARCHITECTURES or data.get("coordinates") != "gaze360":
        raise ValueError("Unsupported checkpoint. Use a best.pt produced by this project's training script.")
    model = build_model(data["architecture"])
    model.load_state_dict(data["model"])
    return model, data


class OnnxGaze(nn.Module):
    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.metadata = self.session.get_modelmeta().custom_metadata_map
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].shape != [1,3,128,128]
                or len(outputs) != 1 or outputs[0].name != "gaze" or outputs[0].shape != [1,3]
                or any(item.type != "tensor(float)" for item in inputs + outputs)
                or self.metadata.get("coordinates") != "gaze360"
                or self.metadata.get("input_profile") != "landmarks6-face-v1"
                or self.metadata.get("architecture") not in ARCHITECTURES):
            raise ValueError("Select a project FP32 ONNX gaze export with matching metadata.")

    def forward(self, image):
        vector, = self.session.run(["gaze"], {"image": image.numpy()})
        return torch.from_numpy(vector)


class Predictor:
    def __init__(self, checkpoint, input_profile=None, threshold=15, *, vertical_threshold=None):
        if Path(checkpoint).suffix.lower() == ".onnx":
            self.model = OnnxGaze(checkpoint)
            self.metadata = self.model.metadata
            self.runtime = "onnxruntime-cpu"
        else:
            self.model, self.metadata = load_checkpoint(checkpoint)
            self.runtime = "pytorch-cpu"
        self.model.eval()
        declared = self.metadata.get("input_profile")
        if declared and input_profile and input_profile != declared:
            raise ValueError("Selected crop conflicts with checkpoint input_profile")
        self.input_profile = declared or input_profile
        if self.input_profile not in PROFILES:
            raise ValueError("Legacy checkpoint has no crop metadata. Explicitly select its training crop (Columbia eye or legacy face).")
        self.vertical_threshold = threshold if vertical_threshold is None else vertical_threshold
        if not np.isfinite([threshold, self.vertical_threshold]).all() or min(threshold, self.vertical_threshold) <= 0:
            raise ValueError("Direction thresholds must be positive and finite")
        self.threshold = threshold
        self.center = None
        self.last_vector = None

    def set_center(self, samples):
        values = np.asarray(samples, dtype=float)
        if values.ndim != 2 or values.shape[1] != 2 or len(values) < 10 or not np.isfinite(values).all():
            raise ValueError("Center calibration needs at least 10 finite yaw/pitch samples")
        if np.max(np.ptp(values, axis=0)) > 10:
            raise ValueError("Unstable calibration; hold head still and look at camera")
        self.center = np.median(values, axis=0)

    @torch.inference_mode()
    def predict_frame(self, frame, *, landmarks=None, face_box=None):
        crop = crop_input(frame, self.input_profile, landmarks=landmarks, face_box=face_box)
        vector = self.model(TRANSFORM(Image.fromarray(crop[:,:,::-1].copy())).unsqueeze(0))[0].numpy()
        self.last_vector = vector.copy()
        yaw, pitch = gaze_angles(vector)
        direction = vector_direction(vector, self.threshold, self.vertical_threshold)
        if direction != "indeterminate" and self.center is not None:
            direction = calibrated_direction(yaw-self.center[0], pitch-self.center[1], self.threshold, self.vertical_threshold)
        return direction, (yaw,pitch), crop
