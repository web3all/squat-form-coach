import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python import vision

from squatform.skeleton import BLAZEPOSE_INDICES


def landmarks_to_keypoints(landmarks, width, height):
    return np.array([(landmarks[index].x * width, landmarks[index].y * height, landmarks[index].visibility) for index in BLAZEPOSE_INDICES], dtype=np.float32)


class MediaPipePoseEstimator:
    def __init__(self, model_path):
        options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)), running_mode=vision.RunningMode.IMAGE, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def _to_keypoints(self, result, rgb_frame):
        if not result.pose_landmarks:
            return None
        height, width = rgb_frame.shape[:2]
        return landmarks_to_keypoints(result.pose_landmarks[0], width, height)

    def estimate_image(self, rgb_image):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image))
        return self._to_keypoints(self._landmarker.detect(image), rgb_image)

    def close(self):
        self._landmarker.close()
