import numpy as np
import torch
import torch.nn.functional as F

from squatform.skeleton import BONE_INDICES, ERROR_MOVABLE_MATRIX, KP, NOT_ASSESSABLE

def masked_bce(logits, labels, mask, pos_weight=None):
    per_entry = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
    return (per_entry * mask).sum() / mask.sum().clamp(min=1.0)

def positive_class_weights(labels):
    assessable = labels != NOT_ASSESSABLE
    positives = ((labels == 1) & assessable).sum(axis=0)
    negatives = ((labels == 0) & assessable).sum(axis=0)
    return torch.tensor(negatives / np.maximum(positives, 1), dtype=torch.float32)

def movable_joint_mask(errors):
    movable_matrix = torch.as_tensor(ERROR_MOVABLE_MATRIX, device=errors.device)
    return (errors @ movable_matrix).clamp(max=1.0)

def bone_lengths(coords):
    bones = torch.as_tensor(BONE_INDICES, device=coords.device)
    return (coords[:, bones[:, 0]] - coords[:, bones[:, 1]]).norm(dim=-1)

def corrector_loss(delta, inputs, targets, errors, bone_weight, still_weight):
    corrected = inputs[..., :2] + delta
    target_coords = targets[..., :2]
    match = ((corrected - target_coords) ** 2).sum(dim=-1).mean()
    bone = ((bone_lengths(corrected) - bone_lengths(target_coords)) ** 2).mean()
    still = ((delta**2).sum(dim=-1) * (1.0 - movable_joint_mask(errors))).mean()
    total = match + bone_weight * bone + still_weight * still
    return total, {"match": match.item(), "bone": bone.item(), "still": still.item()}

def renormalize_coordinates(coords):
    mid_hip = coords[:, [KP["left_hip"], KP["right_hip"]]].mean(dim=1, keepdim=True)
    mid_shoulder = coords[:, [KP["left_shoulder"], KP["right_shoulder"]]].mean(dim=1, keepdim=True)
    torso_length = (mid_shoulder - mid_hip). norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (coords - mid_hip) / torso_length

def classifier_guided_loss(classifier, corrected_coords, confidence, assessable):
    renormalized_coords = renormalize_coordinates(corrected_coords) * confidence[..., None]
    classifier_input = torch.cat([renormalized_coords, confidence[..., None]], dim=-1)
    logits = classifier(classifier_input)
    return masked_bce(logits, torch.zero_like(logits), assessable)

def input_bone_deviation(corrected_coords, inputs):
    return ((bone_lengths(corrected_coords) - bone_lengths(inputs[..., :2])) ** 2).mean()