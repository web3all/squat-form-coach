from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import numpy as np
import torch
from torch import nn

from squatform.feedback.corrections import describe_corrections
from squatform.feedback.structured_input import build_structured_input
from squatform.normalize import denormalize_coordinates
from squatform.real.build_real import CONFIDENCE_THRESHOLD, REQUIRED_FOR_NORMALIZATION, evidence_mask, normalize_detected_keypoints
from squatform.skeleton import KP, NUM_ERRORS, VIEW_ASSESSABLE
from squatform.train_classifier import predict_error_probabilities, predict_logits
from squatform.train_corrector import apply_corrector

MAX_BOTTOM_KNEE_ANGLE_DEG = 150.0

FeedbackFunction = Callable[[np.ndarray, str], str]


class ImagePoseEstimator(Protocol):
    def estimate_image(self, rgb_image) -> Optional[np.ndarray]: ...


@dataclass
class CoachingResult:
    status: str
    message: str
    raw_keypoints: Optional[np.ndarray] = None
    view: Optional[int] = None
    assessable: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ERRORS, dtype=bool))
    probabilities: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ERRORS, dtype=np.float32))
    detected: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ERRORS, dtype=bool))
    corrected_normalized: Optional[np.ndarray] = None
    corrected_pixels: Optional[np.ndarray] = None
    correction_phrases: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    structured_input: str = ""
    feedback_text: str = ""


def knee_angle_deg(raw_keypoints):
    angles = []
    for side in ("left", "right"):
        hip, knee, ankle = (raw_keypoints[KP[f"{side}_{joint}"], :2] for joint in ("hip", "knee", "ankle"))
        thigh, shin = hip - knee, ankle - knee
        cosine = np.dot(thigh, shin) / max(np.linalg.norm(thigh) * np.linalg.norm(shin), 1e-6)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return float(np.mean(angles))


@dataclass
class FormCoach:
    pose_estimator: ImagePoseEstimator
    view_classifier: nn.Module
    error_classifier: nn.Module
    thresholds: np.ndarray
    corrector: nn.Module
    feedback: Optional[FeedbackFunction] = None
    device: torch.device = torch.device("cpu")

    def analyze(self, rgb_image):
        raw_keypoints = self.pose_estimator.estimate_image(rgb_image)
        if raw_keypoints is None:
            return CoachingResult("no_person", "No person found. Retake the photo with your whole body in frame.")
        if any(raw_keypoints[KP[name], 2] < CONFIDENCE_THRESHOLD for name in REQUIRED_FOR_NORMALIZATION):
            return CoachingResult("low_confidence", "Hips or shoulders are hidden. Retake the photo from a clearer angle.", raw_keypoints=raw_keypoints)
        if knee_angle_deg(raw_keypoints) > MAX_BOTTOM_KNEE_ANGLE_DEG:
            return CoachingResult("not_at_bottom", "Retake the photo at the bottom of the squat.", raw_keypoints=raw_keypoints)

        normalized = normalize_detected_keypoints(raw_keypoints[None])
        view = int(predict_logits(self.view_classifier, normalized, self.device).argmax(axis=1)[0])
        assessable = VIEW_ASSESSABLE[view] & evidence_mask(raw_keypoints)
        probabilities = predict_error_probabilities(self.error_classifier, normalized, self.device)[0]
        detected = assessable & (probabilities >= self.thresholds)
        corrected = apply_corrector(self.corrector, normalized, detected[None].astype(np.int8), self.device)[0]
        corrected_pixels = denormalize_coordinates(corrected[..., :2], raw_keypoints)
        phrases = describe_corrections(normalized[0], corrected, detected.astype(np.int8))
        fixes = None
        structured_input = build_structured_input(view, probabilities, self.thresholds, assessable, phrases, fixes)
        feedback_text = self.feedback(rgb_image, structured_input) if self.feedback else ""
        return CoachingResult("ok", "", raw_keypoints=raw_keypoints, view=view, assessable=assessable, probabilities=probabilities,
                              detected=detected, corrected_normalized=corrected, corrected_pixels=corrected_pixels,
                              correction_phrases=phrases, fixes=fixes or [], structured_input=structured_input, feedback_text=feedback_text,)
