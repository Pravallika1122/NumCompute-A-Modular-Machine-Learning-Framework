import numpy as np


class Node:

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        value=None
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:

    def __init__(
        self,
        max_depth=5,
        min_samples_split=2,
        criterion="gini",
        max_features=None
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features

        self.root = None

        self.X_store = None
        self.y_store = None

    def _gini(self, y):

        classes, counts = np.unique(
            y,
            return_counts=True
        )

        p = counts / len(y)

        return 1.0 - np.sum(p ** 2)

    def _entropy(self, y):

        classes, counts = np.unique(
            y,
            return_counts=True
        )

        p = counts / len(y)

        return -np.sum(
            p * np.log2(p + 1e-12)
        )

    def _impurity(self, y):

        if self.criterion == "entropy":
            return self._entropy(y)

        return self._gini(y)

    def _majority_class(self, y):

        values, counts = np.unique(
            y,
            return_counts=True
        )

        return values[np.argmax(counts)]

    def _best_split(self, X, y):

        n_samples, n_features = X.shape

        best_gain = -1
        best_feature = None
        best_threshold = None

        parent_impurity = self._impurity(y)

        features = np.arange(n_features)

        if self.max_features == "sqrt":

            k = max(1, int(np.sqrt(n_features)))

            features = np.random.choice(
                features,
                size=k,
                replace=False
            )

        for feature in features:

            values = np.unique(X[:, feature])

            for threshold in values:

                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if (
                    np.sum(left_mask) == 0
                    or
                    np.sum(right_mask) == 0
                ):
                    continue

                left_impurity = self._impurity(
                    y[left_mask]
                )

                right_impurity = self._impurity(
                    y[right_mask]
                )

                weighted = (
                    np.sum(left_mask) / n_samples
                ) * left_impurity + (
                    np.sum(right_mask) / n_samples
                ) * right_impurity

                gain = parent_impurity - weighted

                if gain > best_gain:

                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _grow_tree(self, X, y, depth):

        n_samples = len(y)

        unique_classes = np.unique(y)

        if len(unique_classes) == 1:
            return Node(value=unique_classes[0])

        if depth >= self.max_depth:
            return Node(
                value=self._majority_class(y)
            )

        if n_samples < self.min_samples_split:
            return Node(
                value=self._majority_class(y)
            )

        feature, threshold = self._best_split(X, y)

        if feature is None:
            return Node(
                value=self._majority_class(y)
            )

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        left = self._grow_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        right = self._grow_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        return Node(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right
        )

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        self.root = self._grow_tree(
            X,
            y,
            depth=0
        )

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

    def _traverse(self, x, node):

        if node.is_leaf:
            return node.value

        if x[node.feature] <= node.threshold:

            return self._traverse(
                x,
                node.left
            )

        return self._traverse(
            x,
            node.right
        )

    def predict(self, X):

        X = np.asarray(X)

        return np.array([
            self._traverse(x, self.root)
            for x in X
        ])