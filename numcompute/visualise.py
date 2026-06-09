import numpy as np
import matplotlib.pyplot as plt


def plot_metric_over_time(
    values,
    metric_name="Metric"
):
    """
    Plot streaming metric values.

    Parameters
    ----------
    values : list or np.ndarray
    metric_name : str
    """

    values = np.asarray(values)

    plt.figure(figsize=(8, 4))
    plt.plot(values, marker="o")

    plt.xlabel("Chunk")
    plt.ylabel(metric_name)

    plt.title(f"{metric_name} Over Time")

    plt.grid(True)

    return plt.gcf()


def compare_models(
    model_names,
    scores,
    metric_name="Accuracy"
):
    """
    Compare model performance.
    """

    plt.figure(figsize=(8, 4))

    plt.bar(model_names, scores)

    plt.ylabel(metric_name)

    plt.title(
        f"Model Comparison ({metric_name})"
    )

    return plt.gcf()


def plot_confusion_matrix(cm):

    cm = np.asarray(cm)

    fig, ax = plt.subplots(
        figsize=(5, 5)
    )

    im = ax.imshow(cm)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    ax.set_title("Confusion Matrix")

    return fig