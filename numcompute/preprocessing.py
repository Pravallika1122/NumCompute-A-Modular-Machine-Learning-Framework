import numpy as np


# ----------------------------
# StandardScaler
# ----------------------------

class StandardScaler:

    def __init__(self):
        self.stats = None

    def fit(self, X):
        X = np.asarray(X)

        self.mean = np.nanmean(X, axis=0)
        self.std = np.nanstd(X, axis=0)

        self.std[self.std == 0] = 1

        return self

    def partial_fit(self, X):

        from .stats import StreamingStats

        if self.stats is None:
            self.stats = StreamingStats()

        self.stats.partial_fit(X)

        self.mean = self.stats.mean_
        self.std = self.stats.std_

        self.std[self.std == 0] = 1

        return self

    def transform(self, X):
        X = np.asarray(X)
        return (X - self.mean) / self.std

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ----------------------------
# MinMaxScaler
# ----------------------------

class MinMaxScaler:

    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, X):
        X = np.asarray(X)

        self.min = np.nanmin(X, axis=0)
        self.max = np.nanmax(X, axis=0)

        self.range = self.max - self.min
        self.range[self.range == 0] = 1

        return self

    def partial_fit(self, X):

        X = np.asarray(X)

        chunk_min = np.nanmin(X, axis=0)
        chunk_max = np.nanmax(X, axis=0)

        if self.min is None:
            self.min = chunk_min
            self.max = chunk_max
        else:
            self.min = np.minimum(self.min, chunk_min)
            self.max = np.maximum(self.max, chunk_max)

        self.range = self.max - self.min
        self.range[self.range == 0] = 1

        return self

    def transform(self, X):
        return (X - self.min) / self.range

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ----------------------------
# Imputer
# ----------------------------

class Imputer:

    def __init__(self):
        self.stats = None

    def fit(self, X):
        X = np.asarray(X)

        self.fill = np.nanmean(X, axis=0)
        self.fill = np.where(np.isnan(self.fill), 0, self.fill)

        return self

    def partial_fit(self, X):

        from .stats import StreamingStats

        if self.stats is None:
            self.stats = StreamingStats()

        self.stats.partial_fit(X)

        self.fill = np.where(
            np.isnan(self.stats.mean_),
            0,
            self.stats.mean_
        )

        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.where(np.isnan(X), self.fill, X)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ----------------------------
# OneHotEncoder
# ----------------------------

class OneHotEncoder:

    def __init__(self):
        self.categories = None

    def fit(self, X):
        X = np.asarray(X)

        self.categories = [
            np.unique(col)
            for col in X.T
        ]

        return self

    def partial_fit(self, X):

        X = np.asarray(X)

        if self.categories is None:

            self.categories = [
                np.unique(col)
                for col in X.T
            ]

        else:

            for i, col in enumerate(X.T):
                self.categories[i] = np.unique(
                    np.concatenate([
                        self.categories[i],
                        np.unique(col)
                    ])
                )

        return self

    def transform(self, X):

        X = np.asarray(X)

        result = []

        for i, col in enumerate(X.T):

            onehot = (
                col[:, None]
                == self.categories[i]
            ).astype(float)

            result.append(onehot)

        return np.hstack(result)

    def fit_transform(self, X):
        return self.fit(X).transform(X)