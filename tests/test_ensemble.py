import numpy as np

from numcompute.ensemble import (
    RandomForestClassifier
)


def test_random_forest_fit():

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

    rf = RandomForestClassifier(
        n_estimators=5
    )

    rf.fit(X, y)

    pred = rf.predict(X)

    assert len(pred) == len(y)


def test_random_forest_partial_fit():

    rf = RandomForestClassifier(
        n_estimators=3
    )

    X1 = np.array([[0],[1]])
    y1 = np.array([0,0])

    X2 = np.array([[2],[3]])
    y2 = np.array([1,1])

    rf.partial_fit(X1, y1)
    rf.partial_fit(X2, y2)

    pred = rf.predict(
        np.array([[0],[3]])
    )

    assert len(pred) == 2
from numcompute.benchmarking import (
    benchmark_model
)


def test_benchmark_model():

    X = np.random.randn(
        50,
        3
    )

    y = (
        X[:,0] > 0
    ).astype(int)

    rf = RandomForestClassifier(
        n_estimators=3
    )

    elapsed = benchmark_model(
        rf,
        X,
        y,
        chunk_size=10
    )

    assert elapsed >= 0