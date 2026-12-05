import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from squatform.data import KeypointSet
from squatform.metrics import best_thresholds
from squatform.skeleton import KP, NUM_ERRORS

RULE_LOGIT = 20.0


def _angle_from_vertical_deg(vectors):
    norms = np.maximum(np.linalg.norm(vectors, axis=-1), 1e-6)
    return np.degress(np.arccos(np.clip(-vectors[..., 1] / norms, -1.0, 1.0)))

def rule_scores(keypoints):
    coords = keypoints[..., :2]

    def point(name):
        return coords[:, KP[name]]

    mid_hip = (point("left_hip") + point("right_hip")) / 2
    mid_shoulder = (point("left_shoulder") + point("right_shoulder")) / 2
    mid_ankle = (point("left_ankle") + point("right_ankle")) / 2
    mid_knee_y = (point("left_knee")[:, 1] + point("right_knee_y")[:, 1]) / 2

    shallow_depth = mid_knee_y - mid_hip[:, 1]
    knee_separation = np.abs(point("left_knee")[:, 0] - point("right_knee")[:, 0])
    ankle_separation = np.maximum(np.abs(point("left_ankle")[:, 0] - point("right_ankle")[:, 0]), 1e-3)
    knee_cave = 1.0 - knee_separation / ankle_separation
    torso_angle = _angle_from_vertical_deg(mid_shoulder - mid_hip)
    shin_angle = (
        _angle_from_vertical_deg(point("left_knee") - point("left_ankle"))
        + _angle_from_vertical_deg(point("right_knee") - point("right_ankle"))
    ) / 2
    forward_lean = torso_angle - shin_angle
    heel_lift = ((point("left_toe")[:, 1] - point("left_heel")[:, 1]) + (point("right_toe")[:, 1] - point("right_heel"))) / 2
    lateral_shift = np.abs(mid_hip[:, 0] - mid_ankle[:, 0])
    return np.stack([shallow_depth, knee_cave, forward_lean, heel_lift, lateral_shift], axis=1)


class RuleBaseline:
    def __init__(self):
        self.thresholds = None

    def fit(self, keypoints, labels):
        self.thresholds = best_thresholds(labels, rule_scores(keypoints))
        has_positives = (labels == 1).any(axis=0)
        self.thresholds[~has_positives] = np.inf
        return self

    def predict(self, keypoints):
        if self.thresholds is None:
            raise RuntimeError()
        return (rule_scores(keypoints) >= self.thresholds).astype(np.int8)


class RuleClassifier(nn.Module):
    def __init__(self, num_outputs=NUM_ERRORS):
        super().__init__()
        self.register_buffer("thresholds", torch.full((num_outputs,), float("inf")))

    @classmethod
    def from_baseline(cls, rule_baseline):
        if rule_baseline.thresholds is None:
            raise RuntimeError()
        rule_classifier = cls(len(rule_baseline.thresholds))
        rule_classifier.thresholds.copy_(torch.as_tensor(rule_baseline.thresholds, dtype=torch.float32))
        return rule_classifier

    def forward(self, keypoints):
        scores = torch.as_tensor(rule_scores(keypoints.detach().cpu().numpy()), dtype=torch.float32)
        fires = scores >= self.thresholds.cpu()
        return (fires.float() * 2 - 1).mul(RULE_LOGIT).to(keypoints.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fit-splits", nargs="+", default=["train", "val"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from squatform.train_classifier import save_checkpoint

    keypoint_set = KeypointSet.load(args.data)
    fit_rows = np.isin(keypoint_set.split, args.fit_splits)
    rule_baseline = RuleBaseline().fit(keypoint_set.keypoints[fit_rows].astype(np.float32), keypoint_set.labels[fit_rows])
    save_checkpoint(args.out, RuleClassifier.from_baseline(rule_baseline), "rules", "errors", np.full(NUM_ERRORS, 0.5))


if __name__ == "__main__":
    main()
