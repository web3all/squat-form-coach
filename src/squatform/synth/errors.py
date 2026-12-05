from dataclasses import replace


from squatform.skeleton import NUM_ERRORS
from squatform.synth.body import SquatParams, UnreachablePoseError, generate_pose
from squatform.synth.config import GeneratorConfig
from squatform.synth.labels3d import label_errors_3d

MAX_ATTEMPTS = 1000


def _lerp(mild, severe, severity):
    return mild + (severe - mild) * severity


def sample_correct_params(body, rng, config=GeneratorConfig(), max_attempts=MAX_ATTEMPTS):
    leg_length = body.thigh + body.shin
    for _ in range(max_attempts):
        params = SquatParams(
            stance_half_width=body.hip_width * rng.uniform(*config.stance_half_width),
            toe_out_deg=rng.uniform(*config.toe_out_deg),
            pelvis_height=leg_length * rng.uniform(*config.pelvis_height),
            pelvis_back=body.thigh * rng.uniform(*config.pelvis_back),
            torso_lean_deg=rng.uniform(*config.torso_lean_deg),
            knee_out_deg=rng.uniform(*config.knee_out_deg),
            pelvis_shift=rng.uniform(*config.pelvis_shift),
            pelvis_tilt_deg=rng.uniform(*config.pelvis_tilt_deg),
            heel_lift_deg=rng.uniform(*config.heel_lift_deg) if config.heel_lift_deg != (0.0, 0.0) else 0.0,
        )
        try:
            pose = generate_pose(body, params)
        except UnreachablePoseError:
            continue
        if not label_errors_3d(pose).any():
            return params
    raise RuntimeError("could not sample a correct squat for this body")


def apply_errors(params, error_indices, severity, rng, config=GeneratorConfig()):
    for error_index in error_indices:
        if error_index == 0:
            params = replace(params,
                             pelvis_height=params.pelvis_height + _lerp(*config.depth_pelvis_height, severity),
                             pelvis_back=params.pelvis_back - _lerp(*config.depth_pelvis_back, severity))
        elif error_index == 1:
            params = replace(params, knee_out_deg=-_lerp(*config.knee_cave_knee_out_deg, severity))
        elif error_index == 2:
            params = replace(params,
                             torso_lean_deg=params.torso_lean_deg + _lerp(*config.lean_torso_lean_deg, severity),
                             pelvis_back=params.pelvis_back + _lerp(*config.lean_pelvis_back, severity))
        elif error_index == 3:
            params = replace(params, heel_lift_deg=_lerp(*config.heel_lift_heel_lift_deg, severity))
        elif error_index == 4:
            direction = rng.choice([-1.0, 1.0])
            params = replace(params,
                             pelvis_shift=direction * _lerp(*config.lateral_pelvis_shift, severity),
                             pelvis_tilt_deg=direction * _lerp(*config.lateral_pelvis_tilt_deg, severity))
        else:
            raise UnreachablePoseError(f"unknown error index {error_index}")
    return params


def sample_incorrect_pose(body, correct_params, rng, max_retries=20, config=GeneratorConfig()):
    for _ in range(max_retries):
        num_errors = rng.choice([1,2,3], p=[0.6,0.3,0.1])
        chosen = sorted(rng.choice(NUM_ERRORS, size=num_errors, replace=False).tolist())
        params = apply_errors(correct_params, chosen, rng.uniform(0, 1), rng, config)
        try:
            pose = generate_pose(body, params)
        except UnreachablePoseError:
            continue
        labels = label_errors_3d(pose)
        if labels[chosen].all():
            return pose, labels
    return None
