import numpy as np

from numcompute.visualise import (
    plot_metric_over_time,
    compare_models,
    plot_confusion_matrix
)


def test_metric_plot():

    fig = plot_metric_over_time(
        [0.5, 0.7, 0.8]
    )

    assert fig is not None


def test_compare_models():

    fig = compare_models(
        ["Tree", "Forest"],
        [0.75, 0.85]
    )

    assert fig is not None


def test_confusion_matrix_plot():

    fig = plot_confusion_matrix(
        np.array([
            [5, 1],
            [2, 7]
        ])
    )

    assert fig is not None