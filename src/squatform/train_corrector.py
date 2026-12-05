import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from squatform.data import CorrectionDataset, KeypointSet
from squatform.losses import corrector_loss
from squatform.metrics import mean_joint_error
from squatform.models.corrector import build_corrector
from squatform.normalize import renormalize_corrected
from squatform.skeleton import BONE_INDICES, ERROR_MOVABLE_MATRIX, PRESENT
from squatform.train_classifier import load_classifier, predict_error_probabilities
from squatform.training import fit


class NearestCorrectPose:
    def __init__(self, train_set):
        self.index_by_view = {}
        for view in np.unique(train_set.view):
            targets = train_set.target_keypoints[train_set.view == view]
            self.index_by_view[int(view)] = (NearestNeighbors(n_neighbors=1).fit(targets[..., :2].reshape(len(targets), -1)), targets)

    def correct(self, keypoints, views):
        corrected = keypoints.copy()
        for view, (neighbors, targets) in self.index_by_view.items():
            selected = views == view
            if selected.any():
                _, nearest = neighbors.kneighbors(keypoints[selected, :, :2].reshape(selected.sum(), -1))
                corrected[selected, :, 2] = targets[nearest[:, 0], :, :2]
        return corrected


@torch.no_grad()
def apply_corrector(model, keypoints, errors, device, batch_size=1024):
    model.eval()
    corrected = keypoints.copy()
    for start in range(0, len(keypoints), batch_size):
        batch = torch.from_numpy(keypoints[start:start + batch_size].astype(np.float32)).to(device)
        batch_errors = torch.from_numpy(errors[start:start + batch_size].astype(np.float32)).to(device)
        corrected[start:start + batch_size, :, :2] += (model(batch, batch_errors) * batch[..., 2:3]).cpu().numpy()
    return corrected


def save_corrector(path, model, model_name):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": model_name, "state_dict": model.state_dict()}, path)


def load_corrector(path, device):
    checkpoint = torch.load(path, map_location=device)
    model = build_corrector(checkpoint["model_name"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["model_name"]


def _masked_mean(values, mask):
    return float((values * mask).sum() / max(mask.sum(), 1.0))


def evaluate_correction(corrected, inputs, targets, errors):
    visible = ((inputs[..., 2] > 0) & (targets[..., 2] > 0)).astype(np.float32)
    displacement = np.linalg.norm(corrected[..., :2] - inputs[..., :2], axis=-1)
    still = (1.0 - np.clip(errors.astype(np.float32) @ ERROR_MOVABLE_MATRIX, 0, 1)) * visible
    parent, children = BONE_INDICES[:, 0], BONE_INDICES[:, 1]
    corrected_bones = np.linalg.norm(corrected[:, parent, :2] - corrected[:, children, :2], axis=-1)
    target_bones = np.linalg.norm(targets[:, parent, :2] - targets[:, children, :2], axis=-1)
    return {
        "mpjpe": _masked_mean(np.linalg.norm(corrected[..., :2] - targets[..., :2], axis=-1), visible),
        "mpjpe_uncorrected": _masked_mean(np.linalg.norm(inputs[..., :2] - targets[..., :2], axis=-1), visible),
        "still_joint_displacement": _masked_mean(displacement, still),
        "bone_length_deviation": _masked_mean(np.abs(corrected_bones -target_bones), visible[:, parent] * visible[:, children]),
    }

def detected_errors(classifier_path, keypoints, labels, device):
    classifier, checkpoint = load_classifier(classifier_path, device)
    probabilities = predict_error_probabilities(classifier, keypoints, device)
    return ((probabilities >= np.array(checkpoint["threshold"])) & (labels >= 0)).astype(np.int8)


def true_errors_the_view_shows(errors_true, labels):
    return ((errors_true == PRESENT) & (labels >= 0)).astype(np.int8)


def rows_with_assessable_error(labels):
    return (labels == PRESENT).any(axis=1)


def error_free_rate(corrected, labels, classifier_path, device):
    classifier, checkpoint = load_classifier(classifier_path, device)
    probabilities = predict_error_probabilities(classifier, renormalize_corrected(corrected), device)
    predicted = probabilities >= np.array(checkpoint["thresholds"])
    assessable = labels >= 0
    return float((~(predicted & assessable).any(axis=1)).mean())


def train_corrector(train_set, val_set, model, device, epochs, batch_size, learning_rate, bone_weight, still_weight, history_path=None):
    loader = DataLoader(CorrectionDataset(train_set, augment=True), batch_size=batch_size, shuffle=True)

    def batch_loss(model, batch):
        inputs, targets, errors = (tensor.to(device) for tensor in batch)
        total, _ = corrector_loss(model(inputs, errors), inputs, targets, errors, bone_weight, still_weight)
        return total

    def validation_score(model):
        corrected = apply_corrector(model, val_set.keypoints, val_set.errors_true, device)
        return -mean_joint_error(corrected, val_set.target_keypoints)

    fit(model, loader, batch_loss, validation_score, epochs, learning_rate, history_path=history_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=["mlp", "gcn", "nearest"], default="gcn")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--eval_classifier", type=Path)
    parser.add_argument("--errors-from", type=Path)
    parser.add_argument("--view-masked-true-errors", action="store_true")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bone_weight", type=float, default=1.0)
    parser.add_argument("--still_weight", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    keypoint_set = KeypointSet.load(args.data)
    train_set, val_set, test_set = (keypoint_set.subset(split) for split in ("train", "val", "test"))
    if args.errors_from:
        input_errors = detected_errors(args.errors_from, test_set.keypoints, test_set.labels, device)
    elif args.view_masked_true_errors:
        input_errors = true_errors_the_view_shows(test_set.errors_true, test_set.labels)
    else:
        input_errors = test_set.errors_true

    if args.model == "nearest":
        corrected = NearestCorrectPose(train_set).correct(test_set.keypoints, test_set.view)
    else:
        if args.checkpoint:
            model, model_name = load_corrector(args.checkpoint, device)
        else:
            model, model_name = build_corrector(args.model).to(device), args.model
            train_corrector(train_set, val_set, model, device, args.epochs, args.batch_size, args.lr, args.bone_weight, args.still_weight, history_path=args.history)
            if args.out:
                save_corrector(args.out, model, model_name)
        corrected = apply_corrector(model, test_set.keypoints, input_errors, device)
    results = evaluate_correction(corrected, test_set.keypoints, test_set.target_keypoints, test_set.errors_true)
    if args.errors_from:
        assessable = test_set.labels >= 0
        results["detected_errors_exact_rate"] = float(((input_errors == test_set.errors_true) | ~assessable).all(axis=1).mean())
    if args.eval_classifier:
        has_assessable_error = rows_with_assessable_error(test_set.labels)
        results["error_free_rate_before"] = error_free_rate(test_set.keypoints[has_assessable_error], test_set.labels[has_assessable_error], args.eval_classifier, device)
        results["error_free_rate_after"] = error_free_rate(corrected[has_assessable_error], test_set.labels[has_assessable_error], args.eval_classifier, device)

    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
