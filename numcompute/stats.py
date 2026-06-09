import numpy as np


# --------------------------------------------------
# Streaming Statistics (Vectorised Welford)
# --------------------------------------------------

class StreamingStats:
    """
    Streaming statistics for feature matrices.

    Supports chunk-wise updates:
        partial_fit(X_chunk)

    Maintains:
        count_
        mean_
        var_
        std_
    """

    def __init__(self):
        self.count_ = 0
        self.mean_ = None
        self.M2_ = None

    def partial_fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        mask = ~np.isnan(X)

        chunk_count = np.sum(mask, axis=0)

        chunk_mean = np.nanmean(X, axis=0)

        centered = X - chunk_mean
        centered[np.isnan(centered)] = 0

        chunk_M2 = np.sum(centered ** 2, axis=0)

        if self.mean_ is None:
            self.count_ = chunk_count
            self.mean_ = chunk_mean
            self.M2_ = chunk_M2

        else:
            delta = chunk_mean - self.mean_

            total_count = self.count_ + chunk_count

            valid = total_count > 0

            new_mean = self.mean_.copy()

            new_mean[valid] = (
                self.mean_[valid]
                + delta[valid] * chunk_count[valid] / total_count[valid]
            )

            self.M2_[valid] = (
                self.M2_[valid]
                + chunk_M2[valid]
                + delta[valid] ** 2
                * self.count_[valid]
                * chunk_count[valid]
                / total_count[valid]
            )

            self.mean_ = new_mean
            self.count_ = total_count

        return self

    @property
    def var_(self):
        return self.M2_ / np.maximum(self.count_ - 1, 1)

    @property
    def std_(self):
        return np.sqrt(self.var_)


# --------------------------------------------------
# Backward Compatibility
# --------------------------------------------------

class RunningStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        x = np.asarray(x)

        for val in x:
            self.n += 1
            delta = val - self.mean
            self.mean += delta / self.n
            self.M2 += delta * (val - self.mean)

    def variance(self):
        return self.M2 / max(self.n - 1, 1)


# --------------------------------------------------
# Existing Functions
# --------------------------------------------------

def mean(x, axis=None):
    return np.nanmean(x, axis=axis)


def median(x, axis=None):
    return np.nanmedian(x, axis=axis)


def std(x, axis=None):
    return np.nanstd(x, axis=axis)


def min_val(x, axis=None):
    return np.nanmin(x, axis=axis)


def max_val(x, axis=None):
    return np.nanmax(x, axis=axis)


def histogram(x, bins=10):
    return np.histogram(x, bins=bins)


def quantiles(x, q):
    return np.nanpercentile(x, q)