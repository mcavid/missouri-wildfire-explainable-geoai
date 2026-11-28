import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def independent_metrics(y, score):
    """Rank-sum ROC and cumulative threshold counts, including tied-score groups."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    positives = int(y.sum())
    negatives = len(y) - positives
    ranks = rankdata(score, method="average")
    roc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    order = np.argsort(-score, kind="stable")
    sorted_scores, sorted_y = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    true_positive = np.cumsum(sorted_y)[ends]
    precision = np.r_[1., true_positive / (ends + 1)]
    recall = np.r_[0., true_positive / positives]
    pr_auc = np.sum(np.diff(recall) * (precision[:-1] + precision[1:]) / 2)
    ap = np.sum(np.diff(recall) * precision[1:])
    return np.array([roc, pr_auc, ap])


def calculate(y, score):
    precision, recall, _ = precision_recall_curve(y, score, pos_label=1, drop_intermediate=False)
    values = np.array([roc_auc_score(y, score), auc(recall, precision), average_precision_score(y, score, pos_label=1)])
    manual = independent_metrics(y, score)
    check(np.allclose(values, manual, rtol=0, atol=1e-12), "Independent metric calculation differs")
    return dict(roc_auc=float(values[0]), pr_auc_trapezoidal=float(values[1]), average_precision=float(values[2]),
                maximum_independent_metric_difference=float(np.max(np.abs(values - manual))))


