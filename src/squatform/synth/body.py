from dataclasses import dataclass

import numpy as np

from squatform.skeleton import KP, NUM_KEYPOINTS

UP = np.array([0.0, 1.0, 0.0])
LATERAL = np.array([1.0, 0.0, 0.0])


class UnreachablePoseError(ValueError):
    pass


@dataclass
class Body:
    thigh: float
    shin: float
    torso: float
    head: float
    upper_arm: float
    forearm: float
    hip_width: float
    shoulder_width: float
    foot_length: float
    heal_to_ankle: float
    ankle_height: float


@dataclass(frozen=True)
class SquatParams:
    stance_half_width: float
    toe_out_deg: float
    pelvis_height: float
    pelvis_back: float
    torso_lean_deg: float
    knee_out_deg: float
    heel_lift_deg: float
    pelvis_shift: float
    pelvis_tilt_deg: float


def sample_body(rng):
    return Body(
        thigh=rng.uniform(0.4, 0.5),
        shin=rng.uniform(0.38, 0.48),
        torso=rng.uniform(0.45, 0.58),
        head=rng.uniform(0.22, 0.28),
        upper_arm=rng.uniform(0.28, 0.34),
        forearm=rng.uniform(0.24, 0.3),
        hip_width=rng.uniform(0.25, 0.35),
        shoulder_width=rng.uniform(0.34, 0.44),
        foot_length=rng.uniform(0.22, 0.28),
        heal_to_ankle=rng.uniform(0.05, 0.07),
        ankle_height=rng.uniform(0.07, 0.09),
    )


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _solve_knee(hip, ankle, thigh, shin, pole):
    hip_to_ankle = ankle - hip
    distance = np.linalg.norm(hip_to_ankle)
    if not abs(thigh - shin) < distance < thigh + shin:
        raise UnreachablePoseError(f"hip-ankle distance {distance:.3f} not reachable")
    axis = hip_to_ankle / distance
    along = (thigh**2 - shin**2 + distance**2) / (2 * distance)
    radius = np.sqrt(thigh**2 - along**2)
    bend_direction = _unit(pole - np.dot(pole, axis) * axis)
    return hip + along * axis + radius * bend_direction


def generate_pose(body, params):
    pose = np.zeros((NUM_KEYPOINTS, 3))
    toe_out = np.radians(params.toe_out_deg)
    heel_lift = np.radians(params.heel_lift_deg)
    tilt = np.radians(params.pelvis_tilt_deg)
    lean = np.radians(params.torso_lean_deg)
    knee_out = np.radians(params.knee_out_deg)

    mid_hip = np.array([params.pelvis_shift, params.pelvis_height, -params.pelvis_back])
    hip_direction = np.array([np.cos(tilt), np.sin(tilt), 0.0])

    for side, prefix in ((1.0, "left"), (-1.0, "right")):
        foot_forward = np.array([side * np.sin(toe_out), 0.0, np.cos(toe_out)])
        foot_outward = np.array([side * np.cos(toe_out), 0.0, -np.sin(toe_out)])
        floor_under_ankle = np.array([side * params.stance_half_width, 0.0, 0.0])
        toe = floor_under_ankle + foot_forward * (body.foot_length - body.heel_to_ankle)
        heel_rest = floor_under_ankle - foot_forward * body.heel_to_ankle
        ankle_rest = floor_under_ankle + UP * body.ankle_height

        lifted_forward = np.cos(heel_lift) * foot_forward - np.sin(heel_lift) * UP
        lifted_up = np.sin(heel_lift) * foot_forward + np.cos(heel_lift) * UP

        def rotate_about_toe(point):
            offset = point -toe
            return toe + np.dot(offset, foot_forward) * lifted_forward + np.dot(offset, UP) * lifted_up

        heel = rotate_about_toe(heel_rest)
        ankle = rotate_about_toe(ankle_rest)
        hip = mid_hip + side * hip_direction * body.hip_width / 2
        knee_pole = np.cos(knee_out) * foot_forward + np.sin(knee_out) * foot_outward
        knee = _solve_knee(hip, ankle, body.thigh, body.shin, knee_pole)

        pose[KP[f"{prefix}_toe"]] = toe
        pose[KP[f"{prefix}_heel"]] = heel
        pose[KP[f"{prefix}_ankle"]] = ankle
        pose[KP[f"{prefix}_knee"]] = knee
        pose[KP[f"{prefix}_hip"]] = hip


    torso_up = np.array([0.0, np.cos(lean), np.sin(lean)])
    torso_forward = np.array([0.0, -np.sin(lean), np.cos(lean)])
    mid_shoulder = mid_hip + body.torso * torso_up
    pose[KP["nose"]] = mid_shoulder + body.head * _unit(torso_up + 0.35 * torso_forward)

    for side, prefix in ((1.0, "left"), (-1.0, "right")):
        shoulder = mid_shoulder + side * LATERAL * body.shoulder_width / 2
        elbow = shoulder + body.upper_arm * _unit(side * 0.35 * LATERAL - 0.75 * torso_up - 0.55 * torso_forward)
        wrist = elbow + body.forearm * _unit(side * 0.15 * LATERAL + 0.85 * torso_up - 0.5 * torso_forward)
        pose[KP[f"{prefix}_shoulder"]] = shoulder
        pose[KP[f"{prefix}_elbow"]] = elbow
        pose[KP[f"{prefix}_wrist"]] = wrist
    return pose
