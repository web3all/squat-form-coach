import argparse
import csv
import itertools
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np

from squatform.data import KeypointSet
from squatform.real.build_real import assessable_labels, has_torso, keypoint_bbox, normalize_detected_keypoints
from squatform.skeleton import ERROR_CODES, KEYPOINT_NAMES, KP, NUM_ERRORS, PRESENT, VIEWS
from squatform.synth.labels3d import ErrorThresholds, canonicalize_real_pose, error_measurements_3d, label_errors_3d

SQUAT_EXERCISE = "6"
MOCAP_SOURCES = {
    "nose": ("joint", 4), "left_shoulder": ("joint", 7), "right_shoulder": ("joint", 12),
    "left_elbow": ("joint", 8), "right_elbow": ("joint", 13), "left_wrist": ("joint", 9), "right_wrist": ("joint", 14),
    "left_hip": ("joint", 16), "right_hip": ("joint", 21), "left_knee": ("joint", 17), "right_knee": ("joint", 22),
    "left_ankle": ("joint", 18), "right_ankle": ("joint", 23), "left_heel": ("joint", 10), "right_heel": ("joint", 25),
    "left_toe": ("joint", 20), "right_toe": ("joint", 25),
}
CAMERA_VIDEO_SUFFIXES = {"c17": "Camera17-30fps.mp4", "c18": "Camera18-30fps-transposed.mp4"}
CAMERA_VIEWS = {
    ("c17", "front"): VIEWS.index("front"), ("c17", "half-profile"): VIEWS.index("45"),
    ("c18", "front"): VIEWS.index("side"), ("c18", "half-profile"): VIEWS.index("45"),
}
SPLIT_NAMES = ("train", "val", "test")
REQUIRED_POSITIVES = tuple((split, error) for split in range(3) for error in (0, 1, 3)) + ((0, 2), (2, 2))


@dataclass
class Rehab24Rep:
    video_id: str
    repetition: int
    person_id: str
    physio_correct: bool
    cam17_orientation: str
    lights_on: bool
    bottom_frame: int
    standing_frame: int
    errors: np.ndarray
    measurements: dict[str, float]
    offset_errors: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def rep_id(self):
        return f"{self.video_id}/{self.repetition}"


def read_squat_rows(segmentation_path):
    with open(segmentation_path, newline="") as handle:
        rows= list(csv.DictReader(handle, delimiter=";"))
    return [row for row in rows if row["exercise_id"] == SQUAT_EXERCISE and row["mocap_erroneous"] != "1"]


def mocap_pose(joints, markers, frame):
    mocap_by_source = {"joint": joints, "marker": markers}
    return np.array([mocap_by_source[MOCAP_SOURCES[name][0]][frame, MOCAP_SOURCES[name][1], :3] for name in KEYPOINT_NAMES])


def mean_knee_angle_deg(pose):
    angles = []
    for side in ("left", "right"):
        thigh = pose[KP[f"{side}_hip"]] - pose[KP[f"{side}_knee"]]
        shin = pose[KP[f"{side}_ankle"]] - pose[KP[f"{side}_knee"]]
        cosine = np.dot(thigh, shin) / (np.linalg.norm(thigh) * np.linalg.norm(shin))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return float(np.mean(angles))


def extract_reps(rows, mocap_root, thresholds, frame_offsets=()):
    mocap_by_video = {}
    reps = []
    for row in rows:
        video_id = row["video_id"]
        if video_id not in mocap_by_video:
            mocap_by_video[video_id] = (
                np.load(mocap_root / "3d_joints" / "Ex6" / f"{video_id}-30fps.npy", allow_pickle=False),
                np.load(mocap_root / "3d_markers" / "Ex6" / f"{video_id}-30fps.npy", allow_pickle=False),
            )
        joints, markers = mocap_by_video[video_id]
        poses = {frame: mocap_pose(joints, markers, frame) for frame in range(int(row["first_frame"]), int(row["last_frame"])+1)}
        poses = {frame: pose for frame, pose in poses.items() if not np.isnan(pose).any()}
        if not poses:
            continue
        knee_angles = {frame: mean_knee_angle_deg(pose) for frame, pose in poses.items()}
        bottom_frame = min(knee_angles, key=knee_angles.get)
        standing_frame = max(knee_angles, key=knee_angles.get)
        canonical = canonicalize_real_pose(poses[bottom_frame], poses[standing_frame])
        offset_errors = {
            offset: label_errors_3d(canonicalize_real_pose(poses[bottom_frame + offset], poses[standing_frame]), thresholds)
            for offset in frame_offsets if bottom_frame + offset in poses
        }
        reps.append(Rehab24Rep(
            video_id=video_id, repetition=int(row["repetition_number"]), person_id=row["person_id"],
            physio_correct=row["physio_correct"] == "1", cam17_orientation=row["cam17_orientation"],
            lights_on=row["lights_on"] == "1", bottom_frame=bottom_frame, standing_frame=standing_frame,
            errors=label_errors_3d(canonical, thresholds), measurements=error_measurements_3d(canonical),
            offset_errors=offset_errors,
        ))
    return reps


def write_reps_table(reps, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    measurement_names = list(reps[0].measurements)
    with open(path, "w", newline="") as handle:
        writer= csv.writer(handle)
        writer.writerow(["rep_id", "person_id", "physio_correct", "cam17_orientation", "lights_on", "bottom_frame", "standing_frame", *ERROR_CODES, *measurement_names])
        for rep in reps:
            writer.writerow([rep.rep_id, rep.person_id, int(rep.physio_correct), rep.cam17_orientation, int(rep.lights_on),
                             rep.bottom_frame, rep.standing_frame, *rep.errors.tolist(),
                             *(f"{rep.measurements[name]:.4f}" for name in measurement_names)])


def physio_check(reps):
    header = "| Physio label | Reps | " + " | ".join(ERROR_CODES) + " | Any error |"
    lines = [header, "|" + "---|" * (len(ERROR_CODES) + 3)]
    for name, wanted in (("correct", True), ("incorrect", False)):
        flags = np.array([rep.errors for rep in reps if rep.physio_correct == wanted])
        if len(flags) == 0:
            continue
        rates = " | ".join(f"{rate:.3f}" for rate in flags.mean(axis=0))
        lines.append(f"| {name} | {len(flags)} | {rates} | {flags.any(axis=1).mean():.3f} |")
    return "\n".join(lines)


def read_frame(video_path, frame_index):
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    found, bgr_frame = capture.read()
    capture.release()
    if not found:
        raise RuntimeError(f"Could not read frame {frame_index} of {video_path}")
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


def camera_rows(reps, video_root, estimator, frames_dir, frame_offset=0):
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = defaultdict(list)
    for rep in reps:
        errors = rep.errors if frame_offset == 0 else rep.offset_errors.get(frame_offset)
        if errors is None:
            continue
        offset_suffix = "" if frame_offset == 0 else f"_f{frame_offset:+d}"
        for camera, suffix in CAMERA_VIDEO_SUFFIXES.items():
            rgb_image = read_frame(video_root / "Ex6" / f"{rep.video_id}-{suffix}", rep.bottom_frame + frame_offset)
            raw_keypoints = estimator.estimate_image(rgb_image)
            if raw_keypoints is None or not has_torso(raw_keypoints):
                continue
            view = CAMERA_VIEWS[(camera, rep.cam17_orientation)]
            image_path = frames_dir / f"{rep.video_id}_rep{rep.repetition:02d}_{camera}-{offset_suffix}.jpg"
            cv2.imwrite(str(image_path), cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
            rows["keypoints"].append(normalize_detected_keypoints(raw_keypoints))
            rows["raw_keypoints"].append(raw_keypoints)
            rows["labels"].append(assessable_labels(errors, view, raw_keypoints))
            rows["errors_true"].append(errors)
            rows["view"].append(rep.person_id)
            rows["rep_id"].append(rep.rep_id)
            rows["image_path"].append(str(image_path))
            rows["bbox"].append(keypoint_bbox(raw_keypoints))
    return rows


def balanced_person_split(groups, labels, num_test=2, num_val=1):
    people = sorted(np.unique(groups).tolist())
    if len(people) < num_test + num_val + 1:
        raise ValueError(f"{len(people)} people cannot fill train, {num_val} val and {num_test} test")
    positives = {person: (labels[groups == person] == PRESENT).sum(axis=0) for person in people}
    row_counts = {person: int((groups == person).sum()) for person in people}
    best_key, best_people_by_split = None, None
    for test_people in itertools.combinations(people, num_test):
        remaining = [person for person in people if person not in test_people]
        for val_people in itertools.combinations(remaining, num_val):
            train_people = tuple(person for person in remaining if person not in val_people)
            people_by_split = (train_people, val_people, test_people)
            split_positives = [sum((positives[person] for person in split_people), np.zeros(NUM_ERRORS, dtype=int))
                               for split_people in people_by_split]
            worst = min(int(split_positives[split][error]) for split, error in REQUIRED_POSITIVES)
            key = (-worst, -sum(row_counts[person] for person in test_people), test_people, val_people)
            if best_key is None or key < best_key:
                best_key, best_people_by_split = key, people_by_split
    split = np.empty(len(groups), dtype="<U5")
    for name, split_people in zip(SPLIT_NAMES, best_people_by_split):
        split[np.isin(groups, split_people)] = name
    return split


def keypoint_set_from_rows(rows, split_by_person=None):
    groups = np.array(rows["group"])
    labels = np.stack(rows["labels"]).astype(np.int8)
    if split_by_person is None:
        split = balanced_person_split(groups, labels)
    else:
        split = np.array([split_by_person[person] for person in groups.tolist()])
    return KeypointSet(
        keypoints=np.stack(rows["keypoints"]).astype(np.float32),
        labels=labels,
        view=np.array(rows["view"], dtype=np.int8),
        group=groups,
        split=split,
        errors_true=np.stack(rows["errors_true"]).astype(np.int8),
        image_path=np.array(rows["image_path"]),
        bbox=np.stack(rows["raw_keypoints"]).astype(np.float32),
        rep_id=np.array(rows["rep_id"]),
    )


def append_rows(base, extra):
    changes = {}
    for array_field in fields(base):
        base_values, extra_values = getattr(base, array_field.name), getattr(extra, array_field.name)
        if (base_values is None) != (extra_values is None):
            raise ValueError(f"{array_field.name} is stored in only one of the two keypoint sets")
        if base_values is not None:
            changes[array_field.name] = np.concatenate([base_values, extra_values])
    return replace(base, **changes)


def with_extra_frames(base, reps, video_root, estimator, frames_dir, frame_offset):
    split_by_person = dict(zip(base.group.tolist(), base.split.tolist()))
    training_reps = [rep for rep in reps if split_by_person.get(rep.person_id) in ("train", "val")]
    rows = defaultdict(list)
    for frame_offset in frame_offset:
        for name, values in camera_rows(training_reps, video_root, estimator, frames_dir, frame_offset).items():
            rows[name].extend(values)
    if not rows:
        return base
    return append_rows(base, keypoint_set_from_rows(rows, split_by_person))


def main():
    from squatform.real.pose_estimation import MediaPipePoseEstimator

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frame-offsets", type=int, nargs="+")
    args = parser.parse_args()

    if args.frame_offsets:
        frame_offsets = tuple(args.frame_offsets)
        reps = extract_reps(read_squat_rows(args.segmentation), args.root, ErrorThresholds(), frame_offsets)
        base = KeypointSet.load(args.out_dir / "rehab24.npz")
        estimator = MediaPipePoseEstimator(args.pose_model)
        try:
            extended = with_extra_frames(base, reps, args.root / "videos", estimator, args.out_dir / "frames",  frame_offsets)
        finally:
            estimator.close()
        extended.save(args.out_dir / "rehab24_stage3.npz")
        counts = {name: int((extended.split == name).sum()) for name in SPLIT_NAMES}
        print(f"{len(extended)} rows ({len(extended) - len(base)} added at offsets {list(frame_offsets)}); per split {counts}; "
              f"written to {args.out_dir / 'rehab24_stage3.npz'}")
        return

    reps = extract_reps(read_squat_rows(args.segmentation), args.root, ErrorThresholds())
    write_reps_table(reps, args.out_dir / "rehab24_reps.tsv")
    (args.out_dir / "physio_check.md").write_text(physio_check(reps) + "\n")
    estimator = MediaPipePoseEstimator(args.pose_model)
    try:
        rows = camera_rows(reps, args.root / "videos", estimator, args.out_dir / "frames")
    finally:
        estimator.close()
    keypoint_set = keypoint_set_from_rows(rows)
    keypoint_set.save(args.out_dir / "rehab24.npz")
    test_people = sorted(set(keypoint_set.subset("test").group.tolist()))
    val_people = sorted(set(keypoint_set.subset("val").group.tolist()))
    print(f"{len(reps)} reps; {len(keypoint_set)} camera rows; test people {test_people}; val people {val_people}; written to {args.out_dir}")
    print(physio_check(reps))


if __name__ == "__main__":
    main()
