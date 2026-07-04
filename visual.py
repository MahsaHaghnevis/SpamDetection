# src/visual.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_label_distribution(labels, title):
    """
    Plot class distribution.
    """

    labels.value_counts().plot(kind="bar", figsize=(6, 4))

    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_top_words(bow_df, title, top_n=10):
    """
    Plot top words from Bag of Words DataFrame.
    """

    top_words = bow_df.sum().sort_values(ascending=False).head(top_n)

    top_words.sort_values().plot(kind="barh", figsize=(8, 5))

    plt.title(title)
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    plt.show()


def plot_svd_2d(X_svd, labels, title):
    """
    Plot 2D SVD result.
    """

    plt.figure(figsize=(7, 5))

    plt.scatter(
        X_svd[:, 0],
        X_svd[:, 1],
        c=labels,
        alpha=0.8
    )

    plt.title(title)
    plt.xlabel("SVD Component 1")
    plt.ylabel("SVD Component 2")
    plt.tight_layout()
    plt.show()


def plot_metrics(metrics, title):
    """
    Plot evaluation metrics.
    """

    metrics_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    metrics_df.plot(
        x="Metric",
        y="Score",
        kind="bar",
        legend=False,
        figsize=(7, 4)
    )

    plt.title(title)
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_confusion(y_true, y_pred, title):
    """
    Plot confusion matrix.
    """

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm)

    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.xticks([0, 1], ["Ham", "Spam"])
    plt.yticks([0, 1], ["Ham", "Spam"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.show()