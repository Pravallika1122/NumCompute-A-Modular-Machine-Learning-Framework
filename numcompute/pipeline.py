import numpy as np


# ----------------------------
# Pipeline
# ----------------------------

import numpy as np


class Pipeline:

    def __init__(self, steps):
        self.steps = steps

    def fit(self, X, y=None):

        X = np.asarray(X)

        for i, (_, step) in enumerate(self.steps):

            is_last = (i == len(self.steps) - 1)

            if is_last and y is not None and hasattr(step, "fit"):

                step.fit(X, y)

            else:

                if hasattr(step, "fit"):
                    step.fit(X)

                if hasattr(step, "transform"):
                    X = step.transform(X)

        return self

    def partial_fit(self, X, y=None):

        X = np.asarray(X)

        for i, (_, step) in enumerate(self.steps):

            is_last = (i == len(self.steps) - 1)

            if is_last and y is not None:

                if hasattr(step, "partial_fit"):
                    step.partial_fit(X, y)

            else:

                if hasattr(step, "partial_fit"):
                    step.partial_fit(X)

                elif hasattr(step, "fit"):
                    step.fit(X)

                if hasattr(step, "transform"):
                    X = step.transform(X)

        return self

    def transform(self, X):

        X = np.asarray(X)

        for _, step in self.steps:

            if hasattr(step, "transform"):
                X = step.transform(X)

        return X

    def predict(self, X):

        X = np.asarray(X)

        for i, (_, step) in enumerate(self.steps):

            is_last = (i == len(self.steps) - 1)

            if is_last:

                if hasattr(step, "predict"):
                    return step.predict(X)

            else:

                if hasattr(step, "transform"):
                    X = step.transform(X)

        raise AttributeError(
            "Final pipeline step must implement predict()"
        )

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ----------------------------
# FeatureUnion
# ----------------------------

class FeatureUnion:
    def __init__(self, transformers):
        """
        Parameters
        ----------
        transformers : list of (name, transformer)
        """
        self.transformers = transformers

    def fit(self, X):
        X = np.asarray(X)

        for _, t in self.transformers:
            if hasattr(t, "fit"):
                t.fit(X)

        return self

    def transform(self, X):
        X = np.asarray(X)

        outputs = []
        for _, t in self.transformers:
            if hasattr(t, "transform"):
                outputs.append(t.transform(X))

        return np.hstack(outputs)

    def fit_transform(self, X):
        """
        Fit and transform in one step.
        """
        return self.fit(X).transform(X)