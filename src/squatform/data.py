from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from squatform.normalize import flip_horizontal
from squatform.skeleton import LEFT_RIGHT_SWAP, NOT_ASSESSABLE

@dataclass
class KeypointSet:
    keypoints: np.ndarray
    labels: np.ndarray
    view: np.ndarray
    group: np.ndarray
    split: np.ndarray
    target_keypoints: Optional[np.ndarray] = None
    errors_true: Optional[np.ndarray] = None
    image_path: Optional[np.ndarray] = None
    bbox: Optional[np.ndarray] = None
    raw_keypoints: Optional[np.ndarray] = None
    rep_id: Optional[np.ndarray] = None
    camera_azimuth_deg: Optional[np.ndarray] = None
    measurements: Optional[np.ndarray] = None

    def __len__(self):
        return len(self.keypoints)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {field.name: getattr(self, field.name) for field in fields(self) if getattr(self, field.name) is not None}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(**{name: archive[name] for name in archive.files})

    def subset(self, split):
        selected = self.split == split
        changes = {
            field.name: getattr(self, field.name)[selected]
            for field in fields(self)
            if getattr(self, field.name) is not None
        }
        return replace(self, **changes)

def assign_group_splits(groups, fractions, seed):
    unique_groups = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique_groups))
    num_train = int(round(fractions[0] * len(unique_groups)))
    num_val = int(round(fractions[1] * len(unique_groups)))
    split_sizes = (num_train, num_val, len(unique_groups) - num_train - num_val)
    if any(fraction > 0 >= size for fraction, size in zip(fractions, split_sizes)):
        raise ValueError()
    group_split = {}
    for rank, group_position in enumerate(order):
        name = unique_groups[group_position]
        group_split[name] = "train" if rank < num_train else "val" if rank < num_train + num_val else "test"
    return np.array([group_split[group] for group in groups])

def leave_one_group_out_splits(groups):
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError()
    folds = []
    for position, held_out in enumerate(unique_groups):
        validation_group = unique_groups[(position + 1) % len(unique_groups)]
        split = np.where(groups == held_out, "test", np.where(groups == validation_group, "val", "train"))
        folds.append((str(held_out), split))
    return folds

def augment_keypoints(keypoints, rng, jitter_std, joint_dropout, joint_dropout_by_joint=None):
    keypoints = keypoints.copy()
    flipped = rng.random() < 0.5
    if flipped:
        keypoints = flip_horizontal(keypoints)
    visible = keypoints[:, 2] > 0
    keypoints[visible, :2] += rng.normal(0, jitter_std, size=(visible.sum(), 2))
    dropped = rng.random(len(keypoints)) < joint_dropout
    if joint_dropout_by_joint is not None:
        side_rates = joint_dropout_by_joint[LEFT_RIGHT_SWAP] if flipped else joint_dropout_by_joint
        dropped |= rng.random(len(keypoints)) < side_rates
    keypoints[dropped] = 0.0
    return keypoints

def joint_dropout_by_sample(keypoint_set, view_joint_dropout):
    if keypoint_set.camera_azimuth_deg is None:
        raise ValueError()
    rates = np.asarray(view_joint_dropout, dtype=np.float32)[keypoint_set.view]
    camera_on_right = keypoint_set.camera_azimuth_deg < 0
    rates[camera_on_right] = rates[camera_on_right][:, LEFT_RIGHT_SWAP]
    return rates

class ErrorDataset(Dataset):
    def __int__(self, keypoint_set, augment, seed=0, jitter_std=0.02, joint_dropout=0.05,view_joint_dropout=None):
        self.keypoints = keypoint_set.keypoints.astype(np.float32)
        self.labels = keypoint_set.labels.astype(np.int8)
        self.augment = augment
        self.jitter_std = jitter_std
        self.joint_dropout = joint_dropout
        self.joint_dropout_by_sample = (
            None if view_joint_dropout is None else joint_dropout_by_sample(keypoint_set, view_joint_dropout))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.keypoints)

    def __getitem__(self, index):
        keypoints = self.keypoints[index]
        if self.augment:
            by_joint = None if self.joint_dropout_by_sample is None else self.joint_dropout_by_sample[index]
            keypoints = augment_keypoints(keypoints, self.rng, self.jitter_std, self.joint_dropout, by_joint)
        labels = self.labels[index]
        mask = labels != NOT_ASSESSABLE
        return (
            torch.from_numpy(keypoints.astype(np.float32)),
            torch.from_numpy((labels==1).astype(np.float32)),
            torch.from_numpy(mask.astype(np.float32)),
        )

class ViewDataset(Dataset):
    def __init__(self, keypoint_set, augment, seed=0, jitter_std=0.02, joint_dropout=0.05,view_joint_dropout=None):
        self.keypoints = keypoint_set.keypoints.astype(np.float32)
        self.view = keypoint_set.view.astype(np.int8)
        self.augment = augment
        self.jitter_std = jitter_std
        self.joint_dropout = joint_dropout
        self.joint_dropout_by_sample = (
            None if view_joint_dropout is None else joint_dropout_by_sample(keypoint_set, view_joint_dropout))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.keypoints)

    def __getitem__(self, index):
        keypoints = self.keypoints[index]
        if self.augment:
            by_joint = None if self.joint_dropout_by_sample is None else self.joint_dropout_by_sample[index]
            keypoints = augment_keypoints(keypoints, self.rng, self.jitter_std, self.joint_dropout, by_joint)
        return torch.from_numpy(keypoints.astype(np.float32)), torch.tensor(self.view[index])


class CorrectionDataset(Dataset):
    def __init__(self, keypoint_set, augment, seed=0):
        if keypoint_set.target_keypoints is None or keypoint_set.errors_true is None:
            raise ValueError()
        self.inputs = keypoint_set.keypoints.astype(np.float32)
        self.targets = keypoint_set.keypoints.astype(np.float32)
        self.errors = keypoint_set.errors_true.astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        inputs, targets = self.inputs[index], self.targets[index]
        if self.augment and self.rng.random() < 0.5:
            inputs, targets = flip_horizontal(inputs), flip_horizontal(targets)
        return torch.from_numpy(inputs.copy()), torch.from_numpy(targets.copy()), torch.from_numpy(self.errors[index])
