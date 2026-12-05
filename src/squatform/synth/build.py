import argparse
from pathlib import Path

import numpy as np

from squatform.data import KeypointSet, assign_group_splits
from squatform.normalize import normalize_keypoints
from squatform.skeleton import NOT_ASSESSABLE, NUM_ERRORS, NUM_KEYPOINTS, VIEW_ASSESSABLE
from squatform.synth.body import generate_pose, sample_body
from squatform.synth.camera import project, sample_camera, view_index
from squatform.synth.config import VARIANTS, GeneratorConfig, load_generator_config, variant_config
from squatform.synth.errors import sample_correct_params, sample_incorrect_pose
from squatform.synth.labels3d import measurement_vector


def _project_with_confidence(pose, camera, look_at):
    keypoints = np.ones((NUM_KEYPOINTS, 3), dtype=np.float32)
    keypoints[:, :2] += project(pose, camera, look_at=look_at)
    return keypoints


def build_synthetic_set(num_bodies, samples_per_body, correct_fraction, seed, config=GeneratorConfig()):
    rng = np.random.default_rng(seed)
    inputs, targets, errors_true, views, groups, azimuths, measurements = [], [], [], [], [], [], []
    for body_index in range(num_bodies):
        body = sample_body(rng)
        correct_params = sample_correct_params(body, rng, config)
        correct_pose = generate_pose(body, correct_params)
        for _ in range(samples_per_body):
            if rng.random() < correct_fraction:
                incorrect_pose, labels = correct_pose, np.zeros(NUM_ERRORS, dtype=np.int8)
            else:
                incorrect_sample = sample_incorrect_pose(body, correct_params, rng, config=config)
                if incorrect_sample is None:
                    continue
                incorrect_pose, labels = incorrect_sample
            camera = sample_camera(rng)
            look_at = incorrect_pose.mean(axis=0)
            incorrect_pixels = _project_with_confidence(incorrect_pose, camera, look_at)
            correct_pixels = _project_with_confidence(correct_pose, camera, look_at)
            inputs.append(normalize_keypoints(incorrect_pixels))
            targets.append(normalize_keypoints(correct_pixels, reference=incorrect_pixels))
            errors_true.append(labels)
            measurements.append(measurement_vector(incorrect_pose))
            views.append(view_index(camera.azimuth_deg))
            azimuths.append(camera.azimuth_deg)
            groups.append(f"body{body_index:06d}")

    errors_true_array = np.array(errors_true, dtype=np.int8)
    view_array = np.array(views, dtype=np.int8)
    labels_array = np.where(VIEW_ASSESSABLE[view_array], errors_true_array, NOT_ASSESSABLE).astype(np.int8)
    group_array = np.array(groups)
    return KeypointSet(
        keypoints=np.array(inputs, dtype=np.float32),
        labels=labels_array,
        view=view_array,
        group=group_array,
        split=assign_group_splits(group_array, (0.8, 0.1, 0.1), seed),
        target_keypoints=np.array(targets, dtype=np.float32),
        errors_true=errors_true_array,
        camera_azimuth_deg=np.array(azimuths, dtype=np.float32),
        measurements=np.array(measurements, dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-bodies", type=int, default=3000)
    parser.add_argument("--samples-per-body", type=int, default=20)
    parser.add_argument("--correct-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    config = GeneratorConfig()
    if args.config is not None:
        config = load_generator_config(args.config)
        if args.variant is not None:
            config = variant_config(config, args.variant)
    keypoint_set = build_synthetic_set(args.num_bodies, args.samples_per_body, args.correct_fraction, args.seed, config=config)
    keypoint_set.save(args.out)
    print(f"Wrote {len(keypoint_set)} samples to {args.out}")
    print("error prevalence:", keypoint_set.errors_true.mean(axis=0).round(3))


if __name__ == "__main__":
    main()
