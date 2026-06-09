import time
import numpy as np


def benchmark(func, *args, repeat=5):

    times = []

    for _ in range(repeat):

        start = time.time()

        func(*args)

        times.append(
            time.time() - start
        )

    return min(times)


def benchmark_model(
    model,
    X,
    y,
    chunk_size=100
):
    """
    Benchmark streaming training time.
    """

    start = time.time()

    for i in range(
        0,
        len(X),
        chunk_size
    ):

        X_chunk = X[i:i + chunk_size]
        y_chunk = y[i:i + chunk_size]

        model.partial_fit(
            X_chunk,
            y_chunk
        )

    return time.time() - start