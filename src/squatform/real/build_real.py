import numpy as np

from squatform.normalize import mask_low_confidence, normalize_keypoints
from squatform.skeleton import ERROR_EVIDENCE_JOINTS, KP, NOT_ASSESSABLE, NUM_ERRORS, VIEW_ASSESSABLE

CONFIDENCE_THRESHOLD = 0.5
REQUIRED_FOR_NORMALIZATION = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")


def evidence_mask(keypoints):
    return np.array(
        [all(keypoints[KP[name], 2] >= CONFIDENCE_THRESHOLD for name in ERROR_EVIDENCE_JOINTS[error_index]) for error_index in range(NUM_ERRORS)]
    )


def has_torso(keypoints):
    return all(keypoints[KP[name], 2] >= CONFIDENCE_THRESHOLD for name in REQUIRED_FOR_NORMALIZATION)


def assessable_labels(errors, view, raw_keypoints):
    labels = errors.astype(np.int8).copy()
    labels[~(VIEW_ASSESSABLE[view] & evidence_mask(raw_keypoints))] = NOT_ASSESSABLE
    return labels


def normalize_detected_keypoints(raw_keypoints, reference=None):
    normalized = mask_low_confidence(normalize_keypoints(raw_keypoints, reference=reference), CONFIDENCE_THRESHOLD)
    normalized[..., 2] = (normalized[..., 2] > 0).astype(np.float32)
    return normalized


def keypoint_bbox(keypoints):
    confident = keypoints[keypoints[:, 2] >= CONFIDENCE_THRESHOLD, :2]
    return np.concatenate([confident.min(axis=0), confident.max(axis=0)]).astype(np.float32)
