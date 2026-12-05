import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from squatform.overlay import save_skeleton_overlay
from squatform.pipeline import FormCoach
from squatform.real.build_real import CONFIDENCE_THRESHOLD
from squatform.skeleton import ERROR_CODES, NOT_ASSESSABLE, NUM_ERRORS, VIEWS

SQUAT_ACTION = "squat"
PENN_LEG_JOINTS = {"left": (7, 9, 11), "right": (8, 10, 12)}
PENN_VIEWS = {"front": VIEWS.index("front"), "left": VIEWS.index("side"), "right": VIEWS.index("side"), "back":None}


def penn_knee_angle_deg(joint_x, joint_y):
    points = np.stack([joint_x, joint_y], axis=-1)
    angles = []
    for hip, knee, ankle in PENN_LEG_JOINTS.values():
        thigh, shin = points[:, hip] - points[:, knee], points[:, ankle] - points[:, knee]
        cosine = (thigh*shin).sum(axis=1) / np.maximum(np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1), 1e-6)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return np.stack(angles, axis=1)


def bottom_frame_index(joint_x, joint_y, visibility):
    leg_visible = np.stack([visibility[:, list(joints)].all(axis=1) for joints in PENN_LEG_JOINTS.values()], axis=1)
    if not leg_visible.any():
        return None
    angles = penn_knee_angle_deg(joint_x, joint_y)
    visible_mean = np.where(leg_visible, angles, 0.0).sum(axis=1) / np.maximum(leg_visible.sum(axis=1), 1)
    return int(np.argmin(np.where(leg_visible.any(axis=1), visible_mean, np.inf)))


def read_squat_clips(labels_dir):
    clips = {}
    squat_clip_count = 0
    for label_path in sorted(labels_dir.glob("*.mat")):
        record = loadmat(label_path)
        if str(record["action"][0] != SQUAT_ACTION):
            continue
        squat_clip_count += 1
        bottom = bottom_frame_index(record["x"], record["y"], record["visibility"])
        if bottom is not None:
            clips[label_path.name] = {"view_label": str(record["pose"][0]), "bottom_frame": bottom}
    return clips, squat_clip_count


def frame_member_name(clip_id, frame_index):
    return f"Penn_Action/frames/{clip_id}/{frame_index + 1:06d}.jpg"


def extract_members(archive_path, wanted, out_dir):
    with tarfile.open(archive_path) as archive:
        members = [member for member in archive if member.name in wanted]
        archive.extractall(out_dir, members=members, filter="data")
    return len(members)


def extract_squat_bottom_frames(archive_path, raw_dir):
    with tarfile.open(archive_path) as archive:
        label_members = [member for member in archive if member.name.startswith("Penn_Action/labels") and member.name.endswith(".mat")]
        archive.extractall(raw_dir, members=label_members, filter="data")
    clips, squat_clip_count = read_squat_clips(raw_dir / "Penn_Action" / "labels")
    extract_members(archive_path, {frame_member_name(clip_id, clip["bottom_frame"]) for clip_id, clip in clips.items()}, raw_dir)
    return clips, squat_clip_count


def analyze_clips(clips, raw_dir, coach, overlays_dir):
    overlays_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for clip_id, clip in clips.items():
        frame_path = raw_dir / frame_member_name(clip_id, clip["bottom_frame"])
        bgr_image = cv2.imread(str(frame_path))
        if bgr_image is None:
            raise FileNotFoundError(f"Could not read frame {frame_path}")
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        result = coach.analyze(rgb_image)
        record = {"clip_id": clip_id, "image_path": str(frame_path), "view_label": clip["view_label"], "status": result.status}
        if result.status == "ok":
            visible = result.raw_keypoints[:, 2] >= CONFIDENCE_THRESHOLD
            overlay_path = overlays_dir / f"{clip_id}.jpg"
            save_skeleton_overlay(rgb_image, result.raw_keypoints[:, :2], result.corrected_pixels, visible, overlay_path)
            record.update({"overlay_path": str(overlay_path), "predicted_view": VIEWS[result.view],
                           "detected": [code for code, detected in zip(ERROR_CODES, result.detected) if detected], "structured_input": result.structured_input})
        records.append(record)
    return records


def qualitative_examples(records):
    return [{"image_path": record["image_path"], "split": "test", "labels": [NOT_ASSESSABLE] * NUM_ERRORS,
             "structured_input": record["structured_input"], "target_text": "", "clip_id":record["clip_id"]}
            for record in records if record["status"] == "ok"]


def summary_markdown(records, squat_clip_count):
    analyzed = [record for record in records if record["status"] == "ok"]
    lines = ["# Penn Action squats (in the wild, unlabeled form)", "",
             f"Squat clips in the labels: {squat_clip_count}; with a visible leg in some frame: {len(records)}; "
             f"analyzed: {len(analyzed)}.", "", "| Pipeline status | Clips |", "|---|---|"]
    for status, count in sorted(Counter(record["status"] for record in analyzed).items()):
        lines.append(f"| {status} | {count} |")
    lines += ["", "## Predicted view by dataset view label (analyzed clips)", "",
              "| View label | " + " | ".join(f"predicted {view}" for view in VIEWS) + "| Agreement |", "|---|---|---|---|---|"]
    for view_label, expected_view in PENN_VIEWS.items():
        group = [record for record in analyzed if record["view_label"] == view_label]
        if not group:
            continue
        counts = [sum(record["predicted_view"] == view for record in group) for view in VIEWS]
        agreement = "n/a" if expected_view is None else f"{counts[expected_view] / len(group):.2f}"
        lines.append(f"| {view_label} | " + " | ".join(str(count) for count in counts) + f"| {agreement} |")
    lines += ["", "## Detected errors (analyzed clips)", "", "|" + " | ".join(ERROR_CODES) + " |",
              "|" + "---|" * len(ERROR_CODES), "| ",  " | ".join(str(sum(code in record["detected"] for record in analyzed)) for code in ERROR_CODES) + " |"]
    return "\n".join(lines) + "\n"


def main():
    import torch

    from squatform.real.pose_estimation import MediaPipePoseEstimator
    from squatform.train_classifier import load_classifier
    from squatform.train_corrector import load_corrector

    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--view-classifier", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--corrector", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cpu")
    raw_dir = args.out_dir / "raw"
    clips, squat_clip_count = extract_squat_bottom_frames(args.archive, raw_dir)
    view_classifier, _ = load_classifier(args.view_clasfier, device)
    error_classifier, checkpoint = load_classifier(args.classifier, device)
    corrector, _ = load_corrector(args.corrector, device)
    estimator = MediaPipePoseEstimator(args.pose_model)
    try:
        coach = FormCoach(estimator, view_classifier, error_classifier, np.array(checkpoint["thresholds"]), corrector, device=device)
        records = analyze_clips(clips, raw_dir, coach, args.out_dir / "overlays")
    finally:
        estimator.close()
    with open(args.out_dir / "clips.jsonl", "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    examples = qualitative_examples(records)
    with open(args.out_dir / "qualitative_example.jsonl", "w") as handle:
        for example in examples:
            handle.write(json.dumps(example) + "\n")
    summary = summary_markdown(records, squat_clip_count)
    (args.out_dir / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
