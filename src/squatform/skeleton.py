import numpy as np

KEYPOINT_NAMES = (
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_toe", "right_toe",
)
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
KP = {name: index for index, name in enumerate(KEYPOINT_NAMES)}

BLAZEPOSE_INDICES = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)

BONES = (
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_toe"), ("left_ankle", "left_toe"),
    ("right_ankle", "right_heel"), ("right_heel", "right_toe"), ("right_ankle", "right_toe"),
)
BONE_INDICES = np.array([(KP[parent], KP[child]) for parent, child in BONES], dtype=np.int64)

LEFT_RIGHT_SWAP = np.array(
    [KP[name.replace("left_", "TMP_").replace("right_", "left_").replace("TMP_", "right_")] for name in KEYPOINT_NAMES],
    dtype=np.int64
)

ERROR_CODES = ("E1_shallow_depth", "E2_knee_cave", "E3_forward_lean", "E4_heel_lift", "E5_lateral_shift")
NUM_ERRORS = len(ERROR_CODES)

PRESENT, ABSENT, NOT_ASSESSABLE = 1, 0, -1

VIEWS = ("front", "45", "side")
NUM_VIEWS = len(VIEWS)

VIEW_ASSESSABLE = np.array(
    [
        [False, True, False, False, True],
        [True, True, True, True, True],
        [True, False, True, True, False]
    ]
)

_UPPER_BODY = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
_HIPS = ("left_hip", "right_hip")
_KNEES = ("left_knee", "right_knee")

ERROR_MOVABLE_JOINTS = {
    0: _UPPER_BODY + _HIPS + _KNEES,
    1: _KNEES,
    2: _UPPER_BODY + _HIPS + _KNEES,
    3: ("left_heel", "right_heel", "left_ankle", "right_ankle") + _KNEES,
    4: _UPPER_BODY + _HIPS + _KNEES,
}
ERROR_MOVABLE_MATRIX = np.zeros((NUM_ERRORS, NUM_KEYPOINTS), dtype=np.float32)
for _error_index, _joint_names in ERROR_MOVABLE_JOINTS.items():
    ERROR_MOVABLE_MATRIX[_error_index, [KP[name] for name in _joint_names]] = 1.0

ERROR_EVIDENCE_JOINTS = {
    0: _HIPS + _KNEES,
    1: _KNEES + ("left_ankle", "right_ankle"),
    2: ("left_shoulder", "right_shoulder") + _HIPS + _KNEES + ("left_ankle", "right_ankle"),
    3: ("left_heel", "right_heel", "left_toe", "right_toe"),
    4: _HIPS + ("left_ankle", "right_ankle")
}
