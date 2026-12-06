"""Output-vector distillation for gaze regression, not classification logits."""
import hashlib
from pathlib import Path
import torch
from .learning import load_checkpoint


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_teacher(path, expected_hash, fingerprint, metadata, device):
    if not expected_hash or file_sha256(path) != expected_hash:
        raise ValueError('Teacher SHA256 mismatch; use the frozen ResNet18 checkpoint')
    # Loading constructs a model before applying weights; preserve the student's
    # RNG stream so adding the teacher does not change dropout or initialization.
    with torch.random.fork_rng(devices=[]):
        model, checkpoint = load_checkpoint(path)
    if (checkpoint.get('architecture') != 'resnet18-v1' or
            checkpoint.get('dataset_fingerprint') != fingerprint or
            checkpoint.get('input_profile') != metadata['input_profile'] or
            checkpoint.get('dataset_metadata') != metadata):
        raise ValueError('Teacher architecture, coordinates, dataset or crop contract differs')
    model.to(device).eval().requires_grad_(False)
    return model


def gaze_distillation_loss(prediction, target, teacher_prediction, alpha):
    if not 0 < alpha < 1:
        raise ValueError('Distillation alpha must be strictly between zero and one')
    if prediction.shape != target.shape or prediction.shape != teacher_prediction.shape:
        raise ValueError('Student, labels and teacher must have matching gaze-vector shapes')
    # Unit-vector models: preserve the supervised cosine objective exactly.
    label_loss = (1 - (prediction * target).sum(-1)).mean()
    teacher_loss = (1 - (prediction * teacher_prediction.detach()).sum(-1)).mean()
    return (1-alpha)*label_loss + alpha*teacher_loss, label_loss, teacher_loss
