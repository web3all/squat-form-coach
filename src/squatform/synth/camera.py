from dataclasses import dataclass

import numpy as np
from pydantic.v1.class_validators import make_generic_validator

WORLD_UP = np.array([0.0, 1.0, 0.0])


@dataclass(frozen=True)
class Camera:
    azimuth_deg: float
    elevation_deg: float
    distance_m: float
    focal_px: float


def sample_camera(rng):
    return Camera(
        azimuth_deg=rng.uniform(-90, 90),
        elevation_deg=rng.uniform(-5, 15),
        distance_m=rng.uniform(-3, 5),
        focal_px=rng.uniform(-800, 1400),
    )


def view_index(azimuth_deg):
    magnitude = abs(azimuth_deg)
    if magnitude < 30:
        return 0
    if magnitude < 60:
        return 1
    return 2


def project(points, camera, look_at=None):
    target = points.mean(axis=0) if look_at is None else look_at
    azimuth, elevation = np.radians(camera.azimuth_deg), np.radians(camera.elevation_deg)
    position = target + camera.distance_m * np.array([np.sin(azimuth) * np.cos(elevation), np.sin(elevation), np.cos(azimuth) * np.cos(elevation)])
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, WORLD_UP)
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)
    relative = points - position
    depth = relative @ forward
    image_x = camera.focal_px * (relative @ right) / depth
    image_y = -camera.focal_px * (relative @ camera_up) / depth
    return np.stack([image_x, image_y], axis=-1)
