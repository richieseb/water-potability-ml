"""All matplotlib / seaborn figures used by the app and the CLI."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, classification_report)

from .data_cleaning import FEATURES, TARGET

sns.set_theme(style="whitegrid")


def plot_class_distribution(df):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Not potable (0)", "Potable (1)"], counts.values, color=["#d1495b", "#2e86ab"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_title("Class distribution")
    ax.set_ylabel("Samples")
    fig.tight_layout()
    return fig


def plot_missing(df):
    miss = df[FEATURES].isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(x=miss.values, y=miss.index, ax=ax, color="#2e86ab")
    ax.set_title("Missing values per feature")
    ax.set_xlabel("Count")
    fig.tight_layout()
    return fig


def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    return fig


def plot_distributions(df):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.kdeplot(data=df, x=col, hue=TARGET, fill=True, common_norm=False,
                    palette=["#d1495b", "#2e86ab"], ax=ax, warn_singular=False)
        ax.set_title(col)
        if ax.get_legend():
            ax.get_legend().set_title("Potable")
    fig.suptitle("Feature distributions by class", y=1.01)
    fig.tight_layout()
    return fig


def plot_boxplots(df, title="Boxplots (standardised)"):
    z = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=z, orient="h", ax=ax, color="#8ecae6")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_metric_comparison(results: pd.DataFrame):
    """Grouped bars of Recall and F1 (plus Precision) for every model."""
    cols = ["Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    results[cols].plot(kind="bar", ax=ax, color=["#8ecae6", "#2e86ab", "#023047"], width=0.8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=2)
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision, Recall and F1 (positive class = potable)")
    ax.set_ylabel("Score")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig


def plot_confusion(model, X_test, y_test, name=""):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Not potable", "Potable"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {name}")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_roc_pr(models: dict, X_test, y_test):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, m in models.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=a1)
        PrecisionRecallDisplay.from_estimator(m, X_test, y_test, name=name, ax=a2)
    a1.plot([0, 1], [0, 1], "k--", lw=1)
    a1.set_title("ROC curves")
    a2.set_title("Precision-Recall curves")
    fig.tight_layout()
    return fig


def plot_feature_importance(model, name=""):
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_.ravel())
    else:
        return None
    s = pd.Series(vals, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    s.plot(kind="barh", ax=ax, color="#2e86ab")
    ax.set_title(f"Feature importance - {name}")
    fig.tight_layout()
    return fig


def report_text(model, X_test, y_test) -> str:
    return classification_report(y_test, model.predict(X_test),
                                 target_names=["Not potable", "Potable"], zero_division=0)
