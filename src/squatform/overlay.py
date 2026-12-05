import cv2
import numpy as np

from squatform.skeleton import BONE_INDICES

RED = (220, 40, 40)
GREEN = (40, 200, 70)


def draw_skeleton(rgb_image, pixel_coords, visible, color, thickness=3):
    canvas = rgb_image.copy()
    points = np.round(pixel_coords).astype(int)
    for parent, child in BONE_INDICES:
        if visible[parent] and visible[child]:
            cv2.line(canvas, tuple(points[parent]), tuple(points[child]), color, thickness, cv2.LINE_AA)
    for joint_index in np.flatnonzero(visible):
        cv2.circle(canvas, tuple(points[joint_index]), thickness+1, color, -1, cv2.LINE_AA)
    return canvas


def render_comparison(rgb_image, original_pixels, corrected_pixels, visible):
    return draw_skeleton(draw_skeleton(rgb_image, original_pixels, visible, RED), corrected_pixels, visible, GREEN)


def crop_to_skeletons(image, skeletons, visible, margin=0.2):
    points = np.concatenate([skeleton[visible] for skeleton in skeletons])
    (left_x, top_y), (right_x, bottom_y) = points.min(axis=0), points.max(axis=0)
    padding = margin * max(right_x - left_x, bottom_y - top_y)
    height, width = image.shape[:2]
    left, top = int(max(left_x - padding, 0)), int(max(top_y - padding, 0))
    right, bottom = int(min(right_x + padding, width)), int(min(bottom_y + padding, height))
    return image[top:max(bottom, top + 1), left:max(right, left + 1)]


def save_skeleton_overlay(rgb_image, original_pixels, corrected_pixels, visible, out_path):
    overlay = crop_to_skeletons(render_comparison(rgb_image, original_pixels, corrected_pixels, visible),
                                [original_pixels, corrected_pixels], visible)
    if not cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write overlay {out_path}")