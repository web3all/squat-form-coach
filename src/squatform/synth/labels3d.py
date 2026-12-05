from dataclasses import dataclass

import numpy as np

from squatform.skeleton import KP, NUM_ERRORS

REFERENCE_THIGH_M = 0.45


@dataclass(frozen=True)
class ErrorThresholds:
    depth_margin_m: float = 0.109
    knee_to_ankle_separation_ratio: float = 0.9
    lean_minus_shin_deg: float = 17.3
    heel_height_m: float = 0.039
    pelvis_offset_m: float = 0.047
    pelvis_tilt_deg: float = 5.7


def _angle_from_vertical_deg(vector):
    return float(np.degrees(np.arccos(np.clip(vector[1] / np.linalg.norm(vector), -1.0, 1.0))))


def error_measurements_3d(pose):
    left_hip, right_hip = pose[KP["left_hip"]], pose[KP["right_hip"]]
    left_knee, right_knee = pose[KP["left_knee"]], pose[KP["right_knee"]]
    left_ankle, right_ankle = pose[KP["left_ankle"]], pose[KP["right_ankle"]]
    mid_hip = (left_hip + right_hip) / 2
    mid_shoulder = (pose[KP["left_shoulder"]] + pose[KP["right_shoulder"]]) / 2
    mid_ankle = (left_ankle + right_ankle) / 2
    torso_angle = _angle_from_vertical_deg(mid_shoulder - mid_hip)
    shin_angle = (_angle_from_vertical_deg(left_knee - left_ankle) + _angle_from_vertical_deg(right_knee - right_ankle)) / 2
    hip_delta = left_hip - right_hip
    return {
        "hip_above_knee_m": float(mid_hip[1] - (left_knee[1] + right_knee[1]) / 2),
        "knee_to_ankle_separation_ratio": float(abs(left_knee[0] - right_knee[0]) / max(abs(left_ankle[0] - right_ankle[0]), 1e-6)),
        "lean_minus_shin_deg": torso_angle - shin_angle,
        "heel_height_m": float(max(pose[KP["left_heel"], 1], pose[KP["right_heel"], 1])),
        "pelvis_offset_m": float(abs(mid_hip[0] - mid_ankle[0])),
        "pelvis_tilt_deg": float(abs(np.degrees(np.arctan2(hip_delta[1], hip_delta[0])))),
    }

MEASUREMENT_NAMES = ("hip_above_knee_m", "knee_to_ankle_separation_ratio", "lean_minus_shin_deg", "heel_height_m", "pelvis_offset_m", "pelvis_tilt_deg")


def measurement_vector(pose):
    measurements = error_measurements_3d(pose)
    return np.array([measurements[name] for name in MEASUREMENT_NAMES], dtype=np.float32)


def side_measurements_3d(pose):
    mid_hip_x = (pose[KP["left_hip"], 0] + pose[KP["right_hip"], 0]) / 2
    mid_ankle_x = (pose[KP["left_ankle"], 0] + pose[KP["right_ankle"], 0]) / 2
    return {
        "left_knee_inward_m": float(pose[KP["left_knee"], 0] - pose[KP["left_knee"], 0]),
        "right_knee_inward_m": float(pose[KP["right_knee"], 0] - pose[KP["right_knee"], 0]),
        "left_heel_height_m": float(pose[KP["left_heel"], 1]),
        "right_heel_height_m": float(pose[KP["right_heel"], 1]),
        "pelvis_offset_signed_m": float(mid_hip_x - mid_ankle_x),
    }


def label_errors_3d(pose, thresholds=ErrorThresholds()):
    measurements = error_measurements_3d(pose)
    labels = np.zeros(NUM_ERRORS, dtype=np.int8)
    labels[0] = measurements["hip_above_knee_m"] > thresholds.depth_margin_m
    labels[1] = measurements["knee_to_ankle_separation_ratio"] < thresholds.knee_to_ankle_separation_ratio
    labels[2] = measurements["lean_minus_shin_deg"] > thresholds.lean_minus_shin_deg
    labels[3] = measurements["heel_height_m"] > thresholds.heel_height_m
    labels[4] = (measurements["pelvis_offset_m"] > thresholds.pelvis_offset_m or measurements["pelvis_tilt_deg"] > thresholds.pelvis_tilt_deg)
    return labels


def _unit(vector):
    return vector / np.linalg.norm(vector)


def canonicalize_real_pose(pose, standing_pose, reference_thigh_m=REFERENCE_THIGH_M):
    def midpoint(points, left_name, right_name):
        return (points[KP[left_name]] + points[KP[right_name]]) / 2

    up_axis = _unit(midpoint(standing_pose, "left_shoulder", "right_shoulder") - midpoint(standing_pose, "left_ankle", "right_ankle"))
    hip_axis = standing_pose[KP["left_hip"]] - standing_pose[KP["right_hip"]]
    left_axis = _unit(hip_axis - up_axis * np.dot(hip_axis, up_axis))
    rotation = np.stack([left_axis, up_axis, np.cross(left_axis, up_axis)])
    standing_thigh = np.mean([np.linalg.norm(standing_pose[KP[f"{side}_hip"]] - standing_pose[KP[f"{side}_knee"]])
                              for side in ("left", "right")])
    scale = reference_thigh_m / standing_thigh
    floor_height = np.mean([np.dot(standing_pose[KP[f"{side}_heel"]], up_axis) for side in ("left", "right")])
    canonical = pose @ rotation.T * scale
    canonical[:, 1] -= floor_height * scale
    return canonical
