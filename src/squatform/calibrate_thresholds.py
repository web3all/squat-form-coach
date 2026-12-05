import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from squatform.real.ec3d import CORRECT_LABEL, INSTRUCTED_LABEL_NAMES
from squatform.skeleton import ERROR_CODES
from squatform.synth.labels3d import ErrorThresholds, canonicalize_real_pose, error_measurements_3d, label_errors_3d

CORRECT_REP_PERCENTILE = 95.0


def best_f1_threshold(positive_values, negative_values, current, positive_above):
    sign = 1.0 if positive_above else -1.0
    positives, negatives = sign * positive_values , sign * negative_values
    candidates = np.unique(np.concatenate([positives, negatives, [sign * current]]))
    best_score, best_candidates = -1.0, []
    for candidate in candidates:
        true_positives = (positives > candidate).sum()
        false_positives = (negatives > candidate).sum()
        false_negatives =  len(positives) - true_positives
        score = 2 * true_positives / max(2 * true_positives + false_positives + false_negatives, 1)
        if score > best_score + 1e-12:
            best_score, best_candidates = score, [candidate]
        elif abs(score - best_score) <= 1e-12:
            best_candidates.append(candidate)

    if sign * current in best_candidates:
        return float(current)
    return float(sign * min(best_candidates, key=lambda candidate: abs(candidate - sign * current)))

def rep_measurements(reps):
    per_rep = [error_measurements_3d(canonicalize_real_pose(bottom, standing))
               for bottom, standing in zip(reps["bottom_pose"], reps["standing_pose"])]
    return {name: np.array([measurements[name] for measurements in per_rep]) for name in per_rep[0]}

def calibrate(reps, current):
    measurements = rep_measurements(reps)
    label_ids = reps["label_id"]
    correct = label_ids == CORRECT_LABEL
    label_number = {name: number for number, name in INSTRUCTED_LABEL_NAMES.items()}
    shallow = label_ids == label_number["not_low_enough"]
    knees_in = label_ids == label_number["knees_inward"]

    def correct_percentile(name):
        return float(np.percentile(measurements[name][correct], CORRECT_REP_PERCENTILE))

    return replace(
        current,
        depth_margin_m=best_f1_threshold(measurements["hip_above_knee_m"][shallow], measurements["hip_above_knee_m"][correct],
                                         current.depth_margin_m, positive_above=True),
        knee_to_ankle_separation_ratio=best_f1_threshold(
            measurements["knee_to_ankle_separation_ratio"][knees_in], measurements["knee_to_ankle_separation_ratio"][correct],
            current.knee_to_ankle_separation_ratio, positive_above=False),
        lean_minus_shin_deg=correct_percentile("lean_minus_shin_deg"),
        heel_height_m=correct_percentile("heel_height_m"),
        pelvis_offset_m=correct_percentile("pelvis_offset_m"),
        pelvis_tilt_deg=correct_percentile("pelvis_tilt_deg"),
    )

def flag_rates(reps, thresholds):
    flags = np.stack([label_errors_3d(canonicalize_real_pose(bottom, standing), thresholds)
                      for bottom, standing in zip(reps["bottom_pose"], reps["standing_pose"])])
    return {name: flags[reps["label_id"] == number].mean(axis=0).round(3).tolist()
            for number, name in INSTRUCTED_LABEL_NAMES.items() if (reps["label_id"] == number).any()}

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=Path, required=True, help="ec3d_reps_3d.npz written by squatform.real.ec3d")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.reps, allow_pickle=False) as archive:
        reps = {name: archive[name] for name in archive.files}
    current = ErrorThresholds()
    calibrated = calibrate(reps, current)
    report = {
        "error_codes": list(ERROR_CODES),
        "current": asdict(current),
        "calibrated": asdict(calibrated),
        "flag_rates_current": flag_rates(reps, current),
        "flag_rates_calibrated": flag_rates(reps, calibrated),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__=="__main__":
    main()