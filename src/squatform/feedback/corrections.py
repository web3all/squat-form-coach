import numpy as np

from squatform.skeleton import ERROR_MOVABLE_MATRIX, KEYPOINT_NAMES


def describe_corrections(inputs, corrected, errors, min_shift=0.05):
    movable = np.clip(errors.astype(np.float32) @ ERROR_MOVABLE_MATRIX, 0, 1) > 0
    phrases = []
    for joint_index in np.flatnonzero(movable):
        start_x, start_y = inputs[joint_index, :2]
        end_x, end_y = corrected[joint_index, :2]
        directions = []
        vertical_shift = end_y - start_y
        if abs(vertical_shift) >= min_shift:
            directions.append("up" if vertical_shift < 0 else "down")
        outward_shift = abs(end_x) - abs(start_x)
        if abs(outward_shift) >= min_shift:
            directions.append("outward" if outward_shift > 0 else "inward")
        if directions:
            phrases.append(f"{KEYPOINT_NAMES[joint_index].replace('_', ' ')}: move {' and '.join(directions)}")
    return phrases
