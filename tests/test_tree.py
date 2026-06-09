import numpy as np

from numcompute.tree import (
    DecisionTreeClassifier
)


def test_tree_fit_predict():

    X = np.array([
        [0],
        [1],
        [2],
        [3]
    ])

    y = np.array([
        0,
        0,
        1,
        1
    ])

    tree = DecisionTreeClassifier(
        max_depth=2
    )

    tree.fit(X, y)

    pred = tree.predict(X)

    assert len(pred) == len(y)


def test_tree_partial_fit():

    X1 = np.array([[0],[1]])
    y1 = np.array([0,0])

    X2 = np.array([[2],[3]])
    y2 = np.array([1,1])

    tree = DecisionTreeClassifier()

    tree.partial_fit(X1, y1)
    tree.partial_fit(X2, y2)
    
    pred = tree.predict(
        np.array([[0],[3]])
    )

    assert len(pred) == 2