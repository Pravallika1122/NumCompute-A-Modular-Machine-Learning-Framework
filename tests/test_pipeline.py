import numpy as np
from numcompute.pipeline import Pipeline
from numcompute.preprocessing import StandardScaler

def test_pipeline():
    X = np.array([[1,2],[3,4]])
    pipe = Pipeline([("scale", StandardScaler())])
    X2 = pipe.fit(X).transform(X)
    assert X2.shape == X.shape
class DummyModel:

    def fit(self, X, y):
        self.seen = True

    def partial_fit(self, X, y):
        self.seen = True

    def predict(self, X):
        return np.zeros(len(X))


def test_pipeline_partial_fit():

    X = np.array([[1,2],[3,4]])
    y = np.array([0,1])

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", DummyModel())
    ])

    pipe.partial_fit(X, y)


def test_pipeline_predict():

    X = np.array([[1,2],[3,4]])
    y = np.array([0,1])

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", DummyModel())
    ])

    pipe.fit(X, y)

    pred = pipe.predict(X)

    assert len(pred) == len(X)
