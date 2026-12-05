import argparse
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from squatform.data import KeypointSet
from squatform.real.build_real import assessable_labels, has_torso, normalize_detected_keypoints
from squatform.skeleton import ERROR_MOVABLE_MATRIX, KP, NOT_ASSESSABLE, NUM_ERRORS, NUM_KEYPOINTS, VIEWS
from squatform.synth.labels3d import ErrorThresholds, canonicalize_real_pose, label_errors_3d

BODY25_INDICES = (0, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11, 21, 19, 22)

CORRECT_LABEL = 1
INSTRUCTED_LABEL_NAMES = {1: "correct", 2: "feet_too_wide", 3: "knees_inward", 4: "not_low_enough", 5: "front_bent"}
EXCLUDED_LABELS = {10}

CAMERA_VIEWS = {"6_4": VIEWS.index("front"), "6_1": VIEWS.index("side"), "6_2": VIEWS.index("side")}
REAR_CAMERA = "6_3"
REAR_VIEW = VIEWS.index("45")


class NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(module.replace("numpy.core.", "numpy._core."), name)


def load_pickle(path):
    with open(path, "rb") as handle:
        return NumpyOnlyUnpickler(handle, encoding="latin1").load()


@dataclass
class EC3DRep:
    subject: str
    label_id: int
    repetition: int
    bottom_frame: str
    standing_pose: np.ndarray
    bottom_pose: np.ndarray
    detection: dict[str, np.ndarray]

    @property
    def rep_id(self):
        return f"{self.subject}/{self.label_id}/{self.repetition}"


def squat_rep_frames(normalized_contents):
    frames = defaultdict(list)
    for exercise, subject, label_id, repetition, frame_number in normalized_contents["labels"]:
        if exercise == "SQUAT" and int(label_id) not in EXCLUDED_LABELS:
            frames[(str(subject), int(label_id), int(repetition))].append(int(frame_number))
    return {key: [f"frame_{number:06d}" for number in sorted(numbers)] for key, numbers in frames.items()}


def canonical_joints(joints, dimensions):
    if not all(index in joints for index in BODY25_INDICES):
        return None
    return np.array([np.array(joints[index], dtype=np.float64)[:dimensions] for index in BODY25_INDICES])


def detected_keypoints(joints):
    keypoints = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    for canonical_index, body25_index in enumerate(BODY25_INDICES):
        if body25_index in joints:
            keypoints[canonical_index] = (*np.asarray(joints[body25_index], dtype=np.float32)[:2], 1.0)
    return keypoints


def mean_knee_angle_deg(pose):
    angles = []
    for side in ("left", "right"):
        thigh = pose[KP[f"{side}_hip"]] - pose[KP[f"{side}_knee"]]
        shin = pose[KP[f"{side}_ankle"]] - pose[KP[f"{side}_knee"]]
        cosine = np.dot(thigh, shin) / (np.linalg.norm(thigh) * np.linalg.norm(shin))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return float(np.mean(angles))


def extract_reps(raw_contents, normalized_contents):
    reps = []
    for (subject, label_id, repetition), frame_names in squat_rep_frames(normalized_contents).items():
        frames = raw_contents["frames"]["SQUAT"][subject][label_id]
        poses = {name: canonical_joints(frames[name]["3D_gt"], 3) for name in frame_names if name in frames}
        poses = {name: pose for name, pose in poses.items() if pose is not None}
        if not poses:
            continue
        knee_angles = {name: mean_knee_angle_deg(pose) for name, pose in poses.items()}
        bottom_frame = min(knee_angles, key=knee_angles.get)
        standing_frame = max(knee_angles, key=knee_angles.get)
        detections = {camera: detected_keypoints(joints) for camera, joints in frames[bottom_frame]["2D_op"].items()}
        reps.append(EC3DRep(subject, label_id, repetition, bottom_frame, poses[standing_frame], poses[bottom_frame], detections))
    return reps


def instructed_labels(label_id):
    labels = np.full(NUM_ERRORS, NOT_ASSESSABLE, dtype=np.int8)
    if label_id == CORRECT_LABEL:
        labels[[0, 1]] = 0
    elif INSTRUCTED_LABEL_NAMES[label_id] == "not_low_enough":
        labels[0] = 1
    elif INSTRUCTED_LABEL_NAMES[label_id] == "knees_inward":
        labels[1] = 1
    return labels


def derived_errors(rep, thresholds):
    return label_errors_3d(canonicalize_real_pose(rep.bottom_pose, rep.standing_pose), thresholds)


def camera_rows(reps, cameras, thresholds):
    rows = defaultdict(list)
    for rep in reps:
        errors = derived_errors(rep, thresholds)
        for camera, view in cameras.items():
            raw_keypoints = rep.detection.get(camera)
            if raw_keypoints is None or not has_torso(raw_keypoints):
                continue
            rows["keypoints"].append(normalize_detected_keypoints(raw_keypoints))
            rows["raw_keypoints"].append(raw_keypoints)
            rows["labels"].append(assessable_labels(errors, view, raw_keypoints))
            rows["instructed"].append(assessable_labels(instructed_labels(rep.label_id), view, raw_keypoints))
            rows["errors_true"].append(errors)
            rows["view"].append(view)
            rows["group"].append(rep.subject)
            rows["rep_id"].append(rep.rep_id)
            rows["camera"].append(camera)
            rows["label_id"].append(rep.label_id)
    return rows


def keypoint_set_from_rows(rows, labels_key):
    return KeypointSet(
        keypoints=np.stack(rows["keypoints"]).astype(np.float32),
        labels=np.stack(rows[labels_key]).astype(np.int8),
        view=np.array(rows["view"], dtype=np.int8),
        group=np.array(rows["errors_true"]).astype(np.int8),
        split=np.full(len(rows["view"]), "test"),
        raw_keypoints=np.stack(rows["raw_keypoints"]).astype(np.float32),
        rep_id=np.array(rows["rep_id"]),
    )


def still_joint_distance(input_keypoints, candidate_keypoints, errors):
    still = np.clip(errors.astype(np.float32) @ ERROR_MOVABLE_MATRIX, 0, 1) == 0
    usable = still & (input_keypoints[:, 2] > 0) & (candidate_keypoints[:, 2] > 0)
    if not usable.any():
        return np.inf
    return float(np.linalg.norm(input_keypoints[usable, :2] - candidate_keypoints[usable, :2], axis=-1).mean())


def correction_pairs(rows):
    row_count = len(rows["view"])
    candidates = defaultdict(list)
    for row_index in range(row_count):
        if rows["label_id"][row_index] == CORRECT_LABEL and not rows["errors_true"][row_index].any():
            candidates[(rows["group"][row_index], rows["camera"][row_index])].append(row_index)
    pairs = []
    for row_index in range(row_count):
        if rows["label_id"][row_index] == CORRECT_LABEL or not rows["errors_true"][row_index].any():
            continue
        candidate_targets = [
            normalize_detected_keypoints(rows["raw_keypoints"][candidate_index], reference=rows["raw_keypoints"][row_index])
            for candidate_index in candidates.get((rows["group"][row_index], rows["camera"][row_index]), [])
        ]
        distances = [still_joint_distance(rows["keypoints"][row_index], candidate_target, rows["errors_true"][row_index])
                     for candidate_target in candidate_targets]
        if distances and np.isfinite(min(distances)):
            pairs.append((row_index, candidate_targets[int(np.argmin(distances))]))
    selected = [row_index for row_index, _ in pairs]
    pair_set = keypoint_set_from_rows({key: [values[row_index] for row_index in selected] for key, values in rows.items()}, rows["labels"])
    pair_set.target_keypoints = np.stack([target for _, target in pairs]).astype(np.float32)
    return pair_set

def rep_table(reps):
    return {
        "subject": np.array([rep.subject for rep in reps]),
        "label_id": np.array([rep.label_id for rep in reps], dtype=np.int16),
        "rep_id": np.array([rep.rep_id for rep in reps]),
        "standing_pose": np.stack([rep.standing_pose for rep in reps]),
        "bottom_pose": np.stack([rep.bottom_pose for rep in reps]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    reps = extract_reps(load_pickle(args.raw), load_pickle(args.normalized))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "ec3d_reps_3.npz", **rep_table(reps))
    thresholds = ErrorThresholds()
    rows = camera_rows(reps, CAMERA_VIEWS, thresholds)
    keypoint_set_from_rows(rows, "labels").save(args.out_dir / "ec3d.npz")
    keypoint_set_from_rows(rows, "instructed").save(args.out_dir / "ec3d_instructed.npz")
    keypoint_set_from_rows(camera_rows(reps, {REAR_CAMERA: REAR_VIEW}, thresholds), "labels").save(args.out_dir / "ec3d_rear.npz")
    pairs = correction_pairs(rows)
    pairs.save(args.out_dir / "ec3d_pairs.npz")


if __name__ == "__main__":
    main()
