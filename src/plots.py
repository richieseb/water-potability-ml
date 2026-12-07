import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_eda_overview(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.suptitle("Water Potability — EDA", fontsize=14)

    vc = df["Potability"].value_counts().sort_index()
    axes[0].bar(
        ["Not Safe (0)", "Safe (1)"],
        [vc.get(0, 0), vc.get(1, 0)],
        color=["#c05a36", "#539069"],
    )
    axes[0].set_title("Class balance")
    axes[0].set_ylabel("Count")

    ph_vals = df["ph"].dropna()
    axes[1].hist(ph_vals, bins=35, color="#524da3", edgecolor="white", alpha=0.95)
    axes[1].axvline(6.5, color="#d62728", linestyle="--", label="WHO min (6.5)")
    axes[1].axvline(8.5, color="#d62728", linestyle="--", label="WHO max (8.5)")
    axes[1].set_title("pH distribution vs WHO safe range")
    axes[1].set_xlabel("pH")
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_turbidity_and_corr(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for label, grp, col in [
        ("Not Safe", df[df["Potability"] == 0]["Turbidity"].dropna(), "#d99b82"),
        ("Safe", df[df["Potability"] == 1]["Turbidity"].dropna(), "#7aa88b"),
    ]:
        axes[0].hist(grp, bins=30, alpha=0.85, label=label, color=col)
    axes[0].set_title("Turbidity by potability")
    axes[0].set_xlabel("Turbidity (NTU)")
    axes[0].legend()

    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=axes[1],
        annot_kws={"size": 7.5},
    )
    axes[1].set_title("Feature correlations")
    fig.tight_layout()
    return fig


def plot_confusion_comparison(cm_lr: np.ndarray, cm_rf: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Model Comparison — Confusion Matrices", fontsize=13)

    for ax, cm, title in zip(
        axes, [cm_lr, cm_rf], ["Logistic Regression", "Random Forest"]
    ):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Safe", "Safe"],
            yticklabels=["Not Safe", "Safe"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    return fig


def plot_rf_feature_importance(importances: pd.Series) -> plt.Figure:
    fi_sorted = importances.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(fi_sorted.index, fi_sorted.values, color="#5954a6")
    ax.set_title("Feature importance — Random Forest")
    ax.set_xlabel("Importance score")
    fig.tight_layout()
    return fig
