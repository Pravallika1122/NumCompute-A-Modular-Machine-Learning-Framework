import numpy as np

from .metrics import (
    StreamingAccuracy,
    StreamingPrecision,
    StreamingRecall,
    StreamingF1
)


class StreamTrainer:

    def __init__(self, model):

        self.model = model

        self.accuracy = StreamingAccuracy()
        self.precision = StreamingPrecision()
        self.recall = StreamingRecall()
        self.f1 = StreamingF1()

        self.history = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": []
        }

    def partial_fit(self, X_chunk, y_chunk):

        self.model.partial_fit(
            X_chunk,
            y_chunk
        )

        pred = self.model.predict(
            X_chunk
        )

        self.accuracy.update(
            y_chunk,
            pred
        )

        self.precision.update(
            y_chunk,
            pred
        )

        self.recall.update(
            y_chunk,
            pred
        )

        self.f1.update(
            y_chunk,
            pred
        )

        self.history["accuracy"].append(
            self.accuracy.result()
        )

        self.history["precision"].append(
            self.precision.result()
        )

        self.history["recall"].append(
            self.recall.result()
        )

        self.history["f1"].append(
            self.f1.result()
        )

    def metrics(self):

        return {
            "accuracy": self.accuracy.result(),
            "precision": self.precision.result(),
            "recall": self.recall.result(),
            "f1": self.f1.result()
        }