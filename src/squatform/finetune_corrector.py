import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from squatform.data import CorrectionDataset, KeypointSet
from squatform.losses import classifier_guided_loss, corrector_loss, input_bone_deviation, movable_joint_mask
from squatform.skeleton import BONE_INDICES, ERROR_MOVABLE_MATRIX, NOT_ASSESSABLE, PRESENT
from squatform.train_classifier import load_classifier
from squatform.train_corrector import apply_corrector, error_free_rate, load_corrector, save_corrector
from squatform.training import fit, pick_device


def incorrect_rows(keypoint_set):
    selected = (keypoint_set.labels == PRESENT).any(axis=1)
    return KeypointSet(
        keypoints=keypoint_set.keypoints[selected], labels=keypoint_set.labels[selected], view=keypoint_set.view[selected],
        group=keypoint_set.group[selected], split=keypoint_set.split[selected],
    )


def real_tensors(keypoint_set):
    return TensorDataset(
        torch.from_numpy(keypoint_set.keypoints.astype(np.float32)),
        torch.from_numpy((keypoint_set.labels == PRESENT).astype(np.float32)),
        torch.from_numpy((keypoint_set.labels != NOT_ASSESSABLE).astype(np.float32)),
    )


class AlternatingBatches:
    def __init__(self, real_loader, synthetic_loader):
        self.real_loader = real_loader
        self.synthetic_loader = synthetic_loader

    def __len__(self):
        return len(self.real_loader)

    def __iter__(self):
        return zip(self.real_loader, itertools.cycle(self.synthetic_loader))


def guided_real_loss(corrector, classifier, real_batch, guide_weight, bone_weight, still_weight):
    keypoints, errors, assessable = real_batch
    delta = corrector(keypoints, errors) * keypoints[..., 2:3]
    corrected_coords = keypoints[..., :2] + delta
    guide = classifier_guided_loss(classifier, corrected_coords, keypoints[..., :2], assessable)
    bone = input_bone_deviation(corrected_coords, keypoints)
    still = ((delta**2).sum(dim=-1) * (1.0 - movable_joint_mask(errors))).mean()
    return guide_weight * guide + bone_weight * bone + still_weight * still


def evaluate_real_correction(corrected, inputs, errors):
    displacement = np.linalg.norm(corrected[..., :2] - inputs[..., :2], axis=-1)
    visible = (inputs[..., :2] > 0).astype(np.float32)
    still = (1.0 - np.clip(errors.astype(np.float32) @ ERROR_MOVABLE_MATRIX, 0, 1)) * visible
    parents, children = BONE_INDICES[:, 0], BONE_INDICES[:, 1]
    corrected_bones = np.linalg.norm(corrected[:, parents, :2] - corrected[:, children, :2], axis=-1)
    input_bones = np.linalg.norm(inputs[:, parents,:2] - inputs[:, children,:2], axis=-1)
    visible_bones = visible[:, parents] * visible[:, children]
    return {
        "mean_joint_displacement": float((displacement * visible).sum() / max(visible.sum(), 1.0)),
        "still_joint_displacement": float((displacement * still).sum() / max(still.sum(), 1.0)),
        "bone_length_change": float((np.abs(corrected_bones - input_bones) * visible_bones).sum() / max(visible_bones.sum(), 1.0)),
    }


def finetune_corrector(corrector, classifier, real_train, real_val, synthetic_train, device, epochs, batch_size,
                       learning_rate, guide_weight, bone_weight, still_weight, history_path=None):
    classifier.eval()
    for parameter in classifier.parameters():
        parameter.requires_grad = False
    loader = AlternatingBatches(
        DataLoader(real_tensors(real_train), batch_size=batch_size, shuffle=True),
        DataLoader(CorrectionDataset(synthetic_train, augment=True), batch_size=batch_size, shuffle=True),
    )
    validation_batch = tuple(tensor.to(device) for tensor in real_tensors(real_val).tensors)

    def batch_loss(model, batch):
        real_batch, synthetic_batch = batch
        real_batch = tuple(tensor.to(device) for tensor in real_batch)
        inputs, targets, errors = (tensor.to(device) for tensor in synthetic_batch)
        synthetic_loss, _ = corrector_loss(model(inputs, errors), inputs, targets, errors, bone_weight, still_weight)
        return synthetic_loss + guided_real_loss(model, classifier, real_batch, guide_weight, bone_weight, still_weight)

    def validation_score(model):
        return -guided_real_loss(model, classifier, validation_batch, guide_weight, bone_weight, still_weight).item()

    fit(corrector, loader, batch_loss, validation_score, epochs, learning_rate, history_path=history_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--synth", type=Path, required=True)
    parser.add_argument("--init-form", type=Path, required=True)
    parser.add_argument("--train-classifier", type=Path, required=True)
    parser.add_argument("--eval-classifier", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--guide-weight", type=float, default=1.0)
    parser.add_argument("--bone-weight", type=float, default=1.0)
    parser.add_argument("--still-weight", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    real_set = incorrect_rows(KeypointSet.load(args.real))
    synthetic_train = KeypointSet.load(args.synth).subset("train")
    corrector, model_name = load_corrector(args.init_form, device)
    classifier, _ = load_classifier(args.train_classifier, device)
    finetune_corrector(corrector, classifier, real_set.subset("train"), real_set.subset("val"), synthetic_train, device,
                       args.epochs, args.batch_size, args.lr, args.guide_weight, args.bone_weight, args.still_weight, history_path=args.history)
    save_corrector(args.out, corrector, model_name)

    real_test = real_set.subset("test")
    errors = (real_test.labels == PRESENT).astype(np.int8)
    corrected = apply_corrector(corrector, real_test.keypoints, errors, device)
    results = evaluate_real_correction(corrected, real_test.keypoints, errors)
    results["error_free_rate_before"] = error_free_rate(real_test.keypoints, real_test.labels, args.eval_classifier, device)
    results["error_free_rate_after"] = error_free_rate(corrected, real_test.labels, args.eval_classifier, device)
    print(json.dumps(results, indent=2))
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
