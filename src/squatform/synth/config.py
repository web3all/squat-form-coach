import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from squatform.skeleton import NUM_KEYPOINTS, NUM_VIEWS

ZERO_VIEW_JOINT_DROPOUT = tuple(tuple(0.0 for _ in range(NUM_KEYPOINTS)) for _ in range(NUM_VIEWS))
VARIANTS = ("posture", "missing_joints", "v2")


@dataclass(frozen=True)
class GeneratorConfig:
    stance_half_width: tuple = (0.6, 1.0)
    toe_out_deg: tuple = (10.0, 30.0)
    pelvis_height: tuple = (0.35, 0.55)
    pelvis_back: tuple = (0.25, 0.60)
    torso_lean_deg: tuple = (25.0, 50.0)
    knee_out_deg: tuple = (0.0, 10.0)
    pelvis_shift: tuple = (-0.01, 0.01)
    pelvis_tilt_deg: tuple = (-1.5, 1.5)
    heel_lift_deg: tuple = (0.0, 0.0)
    depth_pelvis_height: tuple = (0.12, 0.24)
    depth_pelvis_back: tuple = (0.0, 0.05)
    knee_cave_knee_out_deg: tuple = (12.0, 30.0)
    lean_torso_lean_deg: tuple = (15.0, 30.0)
    lean_pelvis_back: tuple = (0.03, 0.08)
    heel_lift_heel_lift_deg: tuple = (8.0, 20.0)
    lateral_pelvis_shift: tuple = (0.06, 0.14)
    lateral_pelvis_tilt_deg: tuple = (3.0, 8.0)
    view_joint_dropout: tuple = ZERO_VIEW_JOINT_DROPOUT
    source: str = "default"

    def dropout_array(self):
        return np.array(self.view_joint_dropout, dtype=np.float32)

    def has_dropout(self):
        return bool(self.dropout_array().any())

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError()
        converted = {}
        for name, field_value in values.items():
            if name == "source":
                converted[name] = field_value
            elif name == "view_joint_dropout":
                converted[name] = tuple(tuple(float(rate) for rate in row) for row in field_value)
            else:
                converted[name] = tuple(float(bound) for bound in field_value)
        return cls(**converted)


def variant_config(calibrated, variant):
    if variant == "posture":
        return replace(calibrated, view_joint_dropout=ZERO_VIEW_JOINT_DROPOUT, source=f"{calibrated.source}; posture only")
    if variant == "missing_joints":
        return replace(GeneratorConfig(), view_joint_dropout=calibrated.view_joint_dropout, source=f"{calibrated.source}; missing joints only")
    if variant == "v2":
        return calibrated
    raise ValueError(f"Unknown variant {variant}")


def load_generator_config(path):
    values = json.loads(Path(path).read_text())
    return GeneratorConfig.from_dict(values.get("config", values))
