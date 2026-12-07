import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_missing_values(df: pd.DataFrame) -> plt.Figure:
    missing = df.isnull().sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(missing.index, missing.values, color="#524da3")
    ax.set_title("Missing Values by Column")
    ax.set_xlabel("Missing Count")
    ax.set_ylabel("Column")
    fig.tight_layout()
    return fig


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


def plot_all_features_boxplots(df: pd.DataFrame, feature_cols: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for ax, feat in zip(axes.flat, feature_cols):
        g0 = df[df["Potability"] == 0][feat].dropna().values
        g1 = df[df["Potability"] == 1][feat].dropna().values
        bp = ax.boxplot([g0, g1], patch_artist=True)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Not Safe (0)", "Safe (1)"])

        bp["boxes"][0].set_facecolor("#c05a36")
        bp["boxes"][1].set_facecolor("#539069")
        for box in bp["boxes"]:
            box.set_edgecolor("#444444")
            box.set_linewidth(1.0)
        for median in bp["medians"]:
            median.set_color("#222222")
            median.set_linewidth(1.2)
        for whisker in bp["whiskers"]:
            whisker.set_color("#444444")
            whisker.set_linewidth(1.0)
        for cap in bp["caps"]:
            cap.set_color("#444444")
            cap.set_linewidth(1.0)
        for flier in bp["fliers"]:
            flier.set_marker("d")
            flier.set_markersize(3.5)
            flier.set_markerfacecolor("#444444")
            flier.set_markeredgecolor("#444444")
            flier.set_alpha(0.7)

        ax.set_title(feat)
        ax.set_xlabel("Potability")
        ax.set_ylabel(feat)

    fig.tight_layout()
    return fig


def plot_single_feature_dist(df: pd.DataFrame, feature: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for label, grp, col in [
        ("Not Safe (0)", df[df["Potability"] == 0][feature].dropna(), "#d99b82"),
        ("Safe (1)", df[df["Potability"] == 1][feature].dropna(), "#7aa88b"),
    ]:
        ax.hist(grp, bins=30, alpha=0.82, label=label, color=col, edgecolor="white")
    ax.set_title(f"{feature} Distribution by Potability")
    ax.set_xlabel(feature)
    ax.set_ylabel("Count")
    ax.legend()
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
