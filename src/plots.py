import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_missing_values(df: pd.DataFrame) -> plt.Figure:
    missing = df.isnull().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.barplot(x=missing.values, y=missing.index, ax=ax, color="#3b82f6")
    ax.set_title("Missing Values by Column")
    ax.set_xlabel("Missing Count")
    ax.set_ylabel("Column")
    fig.tight_layout()
    return fig


def plot_class_balance(df: pd.DataFrame) -> plt.Figure:
    counts = df["Potability"].value_counts().sort_index()
    labels = ["Not Potable (0)", "Potable (1)"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    sns.barplot(x=labels, y=[counts.get(0, 0), counts.get(1, 0)], ax=ax)
    ax.set_title("Water Potability Class Distribution")
    ax.set_ylabel("Sample Count")
    fig.tight_layout()
    return fig


def plot_feature_by_potability(df: pd.DataFrame, feature: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.histplot(data=df, x=feature, hue="Potability", kde=True, bins=25, ax=axes[0])
    axes[0].set_title(f"{feature} Distribution")
    sns.boxplot(data=df, x="Potability", y=feature, ax=axes[1])
    axes[1].set_title(f"{feature} by Potability")
    fig.tight_layout()
    return fig


def plot_confusion_and_importance(cm: np.ndarray, importances: pd.Series) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Test Set)")

    top_imp = importances.sort_values(ascending=True)
    axes[1].barh(top_imp.index, top_imp.values, color="#0ea5e9")
    axes[1].set_title("Random Forest Feature Importances")
    axes[1].set_xlabel("Importance")
    fig.tight_layout()
    return fig
