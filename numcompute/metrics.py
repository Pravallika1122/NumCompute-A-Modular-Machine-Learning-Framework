import numpy as np


def accuracy(y_true, y_pred):
    """
    Compute classification accuracy.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    return np.mean(y_true == y_pred)


def precision(y_true, y_pred):
    """
    Compute precision for binary classification.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp + 1e-8)


def recall(y_true, y_pred):
    """
    Compute recall for binary classification.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn + 1e-8)


def f1_score(y_true, y_pred):
    """
    Compute F1-score.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r + 1e-8)


def mse(y_true, y_pred):
    """
    Compute mean squared error.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    return np.mean((y_true - y_pred) ** 2)


def confusion_matrix(y_true, y_pred):
    """
    Compute confusion matrix.

    Parameters
    ----------
    y_true, y_pred : np.ndarray of shape (n,)

    Returns
    -------
    np.ndarray of shape (n_classes, n_classes)
    """
    classes = np.unique(y_true)
    matrix = np.zeros((len(classes), len(classes)))

    for i, c1 in enumerate(classes):
        for j, c2 in enumerate(classes):
            matrix[i, j] = np.sum((y_true == c1) & (y_pred == c2))

    return matrix


def roc_auc(y_true, y_scores):
    """
    Compute ROC AUC for binary classification.

    Parameters
    ----------
    y_true : np.ndarray of shape (n,)
    y_scores : np.ndarray of shape (n,)

    Returns
    -------
    float
    """
    sorted_idx = np.argsort(y_scores)
    y_true = y_true[sorted_idx]

    cum_pos = np.cumsum(y_true)
    cum_neg = np.cumsum(1 - y_true)

    auc = np.sum(cum_pos * (1 - y_true)) / (cum_pos[-1] * cum_neg[-1] + 1e-8)
    return auc
# ==================================================
# STREAMING METRICS
# ==================================================

class StreamingAccuracy:

    def __init__(self):
        self.reset()

    def update(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        self.correct += np.sum(y_true == y_pred)
        self.total += len(y_true)

    def result(self):

        if self.total == 0:
            return 0.0

        return self.correct / self.total

    def reset(self):

        self.correct = 0
        self.total = 0


class StreamingPrecision:

    def __init__(self):
        self.reset()

    def update(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        self.tp += np.sum((y_true == 1) & (y_pred == 1))
        self.fp += np.sum((y_true == 0) & (y_pred == 1))

    def result(self):
        return self.tp / (self.tp + self.fp + 1e-8)

    def reset(self):
        self.tp = 0
        self.fp = 0


class StreamingRecall:

    def __init__(self):
        self.reset()

    def update(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        self.tp += np.sum((y_true == 1) & (y_pred == 1))
        self.fn += np.sum((y_true == 1) & (y_pred == 0))

    def result(self):
        return self.tp / (self.tp + self.fn + 1e-8)

    def reset(self):
        self.tp = 0
        self.fn = 0


class StreamingF1:

    def __init__(self):

        self.precision_metric = StreamingPrecision()
        self.recall_metric = StreamingRecall()

    def update(self, y_true, y_pred):

        self.precision_metric.update(y_true, y_pred)
        self.recall_metric.update(y_true, y_pred)

    def result(self):

        p = self.precision_metric.result()
        r = self.recall_metric.result()

        return 2 * p * r / (p + r + 1e-8)

    def reset(self):

        self.precision_metric.reset()
        self.recall_metric.reset()


class StreamingConfusionMatrix:

    def __init__(self, n_classes=2):

        self.n_classes = n_classes
        self.reset()

    def update(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        for t, p in zip(y_true, y_pred):
            self.matrix[int(t), int(p)] += 1

    def result(self):
        return self.matrix

    def reset(self):

        self.matrix = np.zeros(
            (self.n_classes, self.n_classes),
            dtype=int
        )