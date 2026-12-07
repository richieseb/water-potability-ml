"""Command-line run: clean -> train -> evaluate -> save figures, metrics and best model.

Usage:
    python train.py --data data/water_potability.csv [--tune] [--no-cap-outliers]
"""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt

from src import plots
from src.data_cleaning import clean_data, impute_median, load_data, missing_report
from src.modeling import run_experiment


def main():
    p = argparse.ArgumentParser(description="Water potability ML pipeline")
    p.add_argument("--data", default="data/water_potability.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tune", action="store_true", help="grid-search the Random Forest (slower)")
    p.add_argument("--no-cap-outliers", action="store_true")
    a = p.parse_args()

    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    raw = load_data(a.data)
    print("Missing values (raw):\n", missing_report(raw), "\n")
    df, log = clean_data(raw, cap_outliers=not a.no_cap_outliers)
    print("Cleaning log:", log, "\n")

    eda = impute_median(df)
    figs = {
        "class_distribution": plots.plot_class_distribution(df),
        "missing_values": plots.plot_missing(raw),
        "correlation": plots.plot_correlation(eda),
        "distributions": plots.plot_distributions(eda),
        "boxplots": plots.plot_boxplots(eda),
    }

    exp = run_experiment(df, test_size=a.test_size, seed=a.seed, tune_rf=a.tune)
    results = exp["results"]
    print(results.round(3), "\n")
    results.round(4).to_csv(out / "metrics.csv")

    best = results.index[0]  # sorted by F1
    model = exp["models"][best]
    print(f"Best model by F1: {best}\n")
    print(plots.report_text(model, exp["X_test"], exp["y_test"]))

    figs["metric_comparison"] = plots.plot_metric_comparison(results)
    figs["confusion_matrix"] = plots.plot_confusion(model, exp["X_test"], exp["y_test"], best)
    figs["roc_pr"] = plots.plot_roc_pr(exp["models"], exp["X_test"], exp["y_test"])
    fi = plots.plot_feature_importance(model, best)
    if fi is not None:
        figs["feature_importance"] = fi

    for name, fig in figs.items():
        fig.savefig(out / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    joblib.dump(model, out / "best_model.joblib")
    print(f"\nSaved metrics, figures and best model to {out}/")


if __name__ == "__main__":
    main()
