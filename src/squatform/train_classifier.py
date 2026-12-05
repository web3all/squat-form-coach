import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from squatform.data import ErrorDataset, KeypointSet, ViewDataset, leave_one_group_out_splits
from squatform.losses import masked_bce, positive_class_weights
from squatform.metrics import best_thresholds, macro_f1
from squatform.models.classifier import build_classifier
from squatform.skeleton import NUM_ERRORS, NUM_VIEWS
from squatform.synth.config import load_generator_config
from squatform.training import fit, pick_device

@torch.no_grad()
def predict_logits(model, keypoints, device, batch_size=1024):
    model.eval()
    outputs = []
    for start in range(0, len(keypoints), batch_size):
        batch = torch.from_numpy(keypoints[start:start+batch_size]).astype(np.float32).to(device)
        outputs.append(model(batch).cpu().detach().numpy())
    return np.concatenate(outputs)


def predict_error_probabilities(model, keypoints, device):
    return 1.0 / (1.0 + np.exp(-predict_logits(model, keypoints, device)))


def save_checkpoint(path, model, model_name, task, thresholds):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_name": model_name, "task": task, "state_dict": model.state_dict(),
         "thresholds": None if thresholds is None else thresholds.tolist()},
        path
    )


def load_classifier(path, device):
    checkpoint = torch.load(path, map_location=device)
    num_outputs = NUM_ERRORS if checkpoint["task"] == "errors" else NUM_VIEWS
    model = build_classifier(checkpoint["model_name"], num_outputs).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def train_error_classifier(train_set, val_set, model, device, epochs, batch_size, learning_rate, history_path=None, view_joint_dropout=None):
    pos_weight = positive_class_weights(train_set.labels).to(device)
    loader = DataLoader(ErrorDataset(train_set, augment=True, view_joint_dropout=view_joint_dropout), batch_size=batch_size, shuffle=True)

    def batch_loss(model, batch):
        keypoints, labels, mask = (tensor.to(device) for tensor in batch)
        return masked_bce(model(keypoints), labels, mask, pos_weight)

    def validation_score(model):
        probabilities = predict_error_probabilities(model, val_set.keypoints, device)
        return macro_f1(val_set.labels, (probabilities >= 0.5).astype(np.int8))

    fit(model, loader, batch_loss, validation_score, epochs, learning_rate, history_path=history_path)
    return best_thresholds(val_set.labels, predict_error_probabilities(model, val_set.keypoints, device))


def train_view_classifier(train_set, val_set, model, device, epochs, batch_size, learning_rate, history_path=None, view_joint_dropout=None):
    loader = DataLoader(ViewDataset(train_set, augment=True, view_joint_dropout=view_joint_dropout), batch_size=batch_size, shuffle=True)

    def batch_loss(model, batch):
        keypoints, views = (tensor.to(device) for tensor in batch)
        return nn.functional.cross_entropy(model(keypoints), views)

    def validation_score(model):
        predicted = predict_logits(model, val_set.keypoints, device).argmax(axis=1)
        return float((predicted == val_set.view).mean())

    fit(model, loader, batch_loss, validation_score, epochs, learning_rate, history_path=history_path)


def build_initialized_classifier(model_name, num_outputs, init_from, device):
    model = build_classifier(model_name, num_outputs).to(device)
    if init_from:
        model.load_state_dict(torch.load(init_from, map_location=device)["state_dict"])
    return model


def leave_one_group_out_predictions(keypoint_set, model_name, init_from, device, epochs, batch_size, learning_rate, history_path=None):
    probabilities = np.zeros(keypoint_set.labels.shape, dtype=np.float32)
    predictions = np.zeros(keypoint_set.labels.shape, dtype=np.float32)
    for held_out, fold_split in leave_one_group_out_splits(keypoint_set.group):
        fold_set = replace(keypoint_set, split=fold_split)
        model = build_initialized_classifier(model_name, NUM_ERRORS, init_from, device)
        fold_history = None if history_path is None else history_path.with_name(f"{history_path.stem}.{held_out}{history_path.suffix}")
        thresholds = train_error_classifier(fold_set.subset("train"), fold_set.subset("val"), model, device, epochs, batch_size, learning_rate, history_path=fold_history)
        held_out_rows = fold_split == "test"
        probabilities[held_out_rows] = predict_error_probabilities(model, keypoint_set.keypoints[held_out_rows], device)
        predictions[held_out_rows] = (probabilities[held_out_rows] >= thresholds).astype(np.int8)
    return {"probabilities": probabilities, "predictions": predictions, "group": keypoint_set.group}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=["errors", "view"], default="errors")
    parser.add_argument("--model", choices=["mlp", "gcn"], default="gcn")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init-form", type=Path)
    parser.add_argument("--leave-one-group-out", action="store_true")
    parser.add_argument("--prediction-output", type=Path)
    parser.add_argument("--generator-config", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    keypoint_set = KeypointSet.load(args.data)
    if args.leave_one_group_out:
        out_of_fold = leave_one_group_out_predictions(keypoint_set, args.model, args.init_from, device, args.epochs, args.batch_size, args.lr, history_path=args.history)
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.predictions_out, **out_of_fold)
        return

    train_set, val_set = keypoint_set.subset("train"), keypoint_set.subset("val")
    num_outputs = NUM_ERRORS if args.task == "errors" else NUM_VIEWS
    view_joint_dropout = None if args.generator_config is None else load_generator_config(args.generator_config).dropout_array()
    model = build_initialized_classifier(args.model, num_outputs, args.init_from, device)

    threshold = None
    if args.task == "errors":
        threshold = train_error_classifier(args.model, num_outputs, args.init_from, device)
    else:
        train_view_classifier(train_set, val_set, model, device, args.epochs, args.batch_size, args.lr, history_path=args.history, view_joint_dropout=view_joint_dropout)

    save_checkpoint(args.out, model, args.model, args.task, threshold)

if __name__ == "__main__":
    main()

