import numpy as np

from squatform.skeleton import KP, LEFT_RIGHT_SWAP

def normalization_frame(reference):
    reference_coords = reference[...,:2].astype(np.float32)
    mid_hip = reference_coords[...,[KP["left_hip"],KP["right_hip"]],:].mean(axis=-2,keepdims=True)
    mid_shoulder = reference_coords[..., [KP["left_shoulder"], KP["right_shoulder"]],:].mean(axis=-2,keepdims=True)
    torso_length = np.maximum(np.linalg.norm(mid_shoulder - mid_hip, axis=-1, keepdims=True), 1e-6)
    return mid_hip, torso_length

def normalize_keypoints(keypoints, reference=None):
    mid_hip, torso_length = normalization_frame(keypoints if reference is None else reference)
    normalized = keypoints.astype(np.float32).copy()
    normalized[...,:2] = (keypoints[...,:2].astype(np.float32)-mid_hip) / torso_length
    return normalized

def denormalize_coordinates(normalized_coords, reference):
    mid_hip, torso_length = normalization_frame(reference)
    return normalized_coords * torso_length + mid_hip

def renormalize_corrected(keypoints):
    renormalized = normalize_keypoints(keypoints)
    renormalized[renormalized[...,2]==0,:2] = 0.0
    return renormalized

def mask_low_confidence(keypoints, threshold):
    masked = keypoints.copy()
    low_confidence = masked[...,2] < threshold
    masked[low_confidence] = 0.0
    return masked

def flip_horizontal(keypoints):
    flipped = keypoints[...,LEFT_RIGHT_SWAP,:].copy()
    flipped[...,0] = -flipped[...,0]
    return flipped