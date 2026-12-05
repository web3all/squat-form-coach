import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

def per_error_f1(labels, predictions):
    scores = np.full(labels.shape[1], np.nan)
    for error_index in range(labels.shape[1]):
        assessable = labels[:, error_index] >= 0
        if labels[assessable, error_index].sum() > 0:
            scores[error_index] = f1_score(labels[assessable, error_index], predictions[assessable, error_index], zero_division=0)
    return scores

def macro_f1(labels, predictions):
    return float(np.nanmean(per_error_f1(labels, predictions)))

def per_error_average_precision(labels, scores):
    precisions = np.full(labels.shape[1], np.nan)
    for error_index in range(labels.shape[1]):
        assessable = labels[:, error_index] >= 0
        if labels[assessable, error_index].sum() > 0:
            precisions[error_index] = average_precision_score(labels[assessable, error_index], scores[assessable, error_index])
    return precisions


def best_thresholds(labels, scores):
    thresholds = np.full(labels.shape[1], 0.5)
    for error_index in range(labels.shape[1]):
        assessable = labels[:, error_index] >= 0
        if labels[assessable, error_index].sum() == 0:
            continue
        precision, recall, candidates = precision_recall_curve(labels[assessable, error_index], scores[assessable, error_index])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        thresholds[error_index] = candidates[np.argmax(f1)]
    return thresholds


def expected_calibration_error(labels, probabilities, num_bins=10):
    assessable = labels >= 0
    outcomes, confidences = labels[assessable].astype(float), probabilities[assessable]
    bin_index = np.minimum((confidences * num_bins).astype(int), num_bins-1)
    error = 0.0
    for bin_number in range(num_bins):
        in_bin = bin_index == bin_number
        if in_bin.any():
            error += in_bin.mean() * abs(outcomes[in_bin] - confidences[in_bin].mean())
    return float(error)


def group_bootstrap_ci(metric, groups, num_resamples=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    unique_groups, group_of_row = np.unique(groups, return_index=True)
    rows_by_group = [np.floatnonzero(group_of_row == group_number) for group_number in range(len(unique_groups))]
    point = metric(np.arange(len(groups)))
    resampled = []
    for _ in range(num_resamples):
        sampled_groups = rng.integers(0, len(unique_groups), len(rows_by_group))
        resampled.append(metric(np.concatenate([rows_by_group[group_number] for group_number in sampled_groups])))
    lower, upper = np.nanpercentile(resampled, [100 * alpha/2, 100 * (1 - alpha/2)])
    return float(point), float(lower), float(upper)


def mcnemar_pvalue(correct_a, correct_b):
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)

def mean_joint_error(predicted, target):
    return float(np.linalg.norm(predicted[...,:2] - target[...,:2], axis=-1).mean())
