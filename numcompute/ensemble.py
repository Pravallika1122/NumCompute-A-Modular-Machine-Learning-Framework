import numpy as np

from .tree import DecisionTreeClassifier


class RandomForestClassifier:

    def __init__(
        self,
        n_estimators=10,
        max_depth=5,
        min_samples_split=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=None
    ):

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.trees = []

        self.X_store = None
        self.y_store = None

    def _make_tree(self):

        return DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            criterion="gini",
            max_features=self.max_features
        )

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        rng = np.random.default_rng(
            self.random_state
        )

        self.trees = []

        n_samples = len(X)

        for _ in range(self.n_estimators):

            tree = self._make_tree()

            if self.bootstrap:

                idx = rng.choice(
                    n_samples,
                    size=n_samples,
                    replace=True
                )

                X_boot = X[idx]
                y_boot = y[idx]

            else:

                X_boot = X
                y_boot = y

            tree.fit(X_boot, y_boot)

            self.trees.append(tree)

        return self

    def partial_fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        if self.X_store is None:

            self.X_store = X.copy()
            self.y_store = y.copy()

        else:

            self.X_store = np.vstack(
                [self.X_store, X]
            )

            self.y_store = np.concatenate(
                [self.y_store, y]
            )

        self.fit(
            self.X_store,
            self.y_store
        )

        return self

    def predict(self, X):

        X = np.asarray(X)

        predictions = np.array([
            tree.predict(X)
            for tree in self.trees
        ])

        final = []

        for col in predictions.T:

            values, counts = np.unique(
                col,
                return_counts=True
            )

            final.append(
                values[np.argmax(counts)]
            )

        return np.array(final)