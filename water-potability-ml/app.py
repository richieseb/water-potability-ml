"""Streamlit app: Water Potability - cleaning, ML models, Recall / F1 and visualisations.

Run:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import plots
from src.data_cleaning import (FEATURES, TARGET, clean_data, impute_median, load_data,
                               missing_report)
from src.modeling import get_models, run_experiment

DEFAULT_PATH = Path("data/water_potability.csv")

st.set_page_config(page_title="Water Potability ML", page_icon="💧", layout="wide")
st.title("💧 Water Potability Prediction")
st.caption("Data cleaning → ML models → Recall & F1 evaluation → visualisations")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    upload = st.file_uploader("Upload water_potability.csv", type="csv")
    cap_outliers = st.checkbox("Cap outliers (1.5 × IQR)", value=True)
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    seed = st.number_input("Random seed", value=42, step=1)
    model_names = st.multiselect("Models", list(get_models().keys()),
                                 default=list(get_models().keys()))
    tune_rf = st.checkbox("Tune Random Forest (grid search, slower)", value=False)
    run = st.button("Train / re-train", type="primary")

# ---------------------------------------------------------------- data
source = upload if upload is not None else (DEFAULT_PATH if DEFAULT_PATH.exists() else None)
if source is None:
    st.info("Upload the Kaggle **water_potability.csv** in the sidebar, or place it at "
            "`data/water_potability.csv`.")
    st.stop()

try:
    raw = load_data(source)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load dataset: {e}")
    st.stop()

df, log = clean_data(raw, cap_outliers=cap_outliers)
eda = impute_median(df)

tab_data, tab_eda, tab_model, tab_predict = st.tabs(
    ["1. Data & Cleaning", "2. EDA", "3. Models (Recall / F1)", "4. Predict"])

# ---------------------------------------------------------------- tab 1
with tab_data:
    c1, c2 = st.columns(2)
    c1.subheader("Raw data")
    c1.write(f"{raw.shape[0]} rows × {raw.shape[1]} columns")
    c1.dataframe(raw.head(10))
    c2.subheader("Missing values (raw)")
    c2.dataframe(missing_report(raw))

    st.subheader("Cleaning summary")
    m = st.columns(5)
    m[0].metric("Duplicates removed", log["duplicates_removed"])
    m[1].metric("Invalid values → NaN", log["invalid_values_set_to_nan"])
    m[2].metric("Outliers capped", log["outliers_capped"])
    m[3].metric("Rows after cleaning", log["rows_after"])
    m[4].metric("Missing remaining", log["missing_after_cleaning"])
    st.markdown(
        "Remaining missing values are **median-imputed inside the model pipeline**, fitted on "
        "the training split only, so nothing leaks from the test set.")
    a, b = st.columns(2)
    with a:
        show(plots.plot_missing(raw))
    with b:
        show(plots.plot_class_distribution(df))

# ---------------------------------------------------------------- tab 2
with tab_eda:
    st.subheader("Descriptive statistics (after cleaning + median fill, for EDA only)")
    st.dataframe(eda[FEATURES].describe().T.round(3))
    show(plots.plot_correlation(eda))
    show(plots.plot_distributions(eda))
    show(plots.plot_boxplots(eda))

# ---------------------------------------------------------------- tab 3
key = (cap_outliers, test_size, int(seed), tuple(model_names), tune_rf, len(df))
if run or st.session_state.get("exp_key") != key and "exp" not in st.session_state:
    if not model_names:
        st.warning("Select at least one model.")
    else:
        with st.spinner("Training models..."):
            st.session_state["exp"] = run_experiment(df, model_names, test_size, int(seed), tune_rf)
            st.session_state["exp_key"] = key

with tab_model:
    exp = st.session_state.get("exp")
    if exp is None:
        st.info("Choose models in the sidebar and press **Train / re-train**.")
    else:
        if st.session_state.get("exp_key") != key:
            st.warning("Settings changed since the last run. Press **Train / re-train** to refresh.")
        results = exp["results"]
        best = results.index[0]
        st.subheader("Test-set metrics (positive class = potable)")
        st.dataframe(results.round(3).style.highlight_max(axis=0, color="#cfe8ff"),
                     use_container_width=True)
        st.success(f"Best model by F1: **{best}** "
                   f"(Recall {results.loc[best, 'Recall']:.3f}, F1 {results.loc[best, 'F1']:.3f})")
        show(plots.plot_metric_comparison(results))
        show(plots.plot_roc_pr(exp["models"], exp["X_test"], exp["y_test"]))

        st.subheader("Inspect a model")
        chosen = st.selectbox("Model", list(results.index), index=0)
        mdl = exp["models"][chosen]
        a, b = st.columns(2)
        with a:
            show(plots.plot_confusion(mdl, exp["X_test"], exp["y_test"], chosen))
        with b:
            fi = plots.plot_feature_importance(mdl, chosen)
            if fi is not None:
                show(fi)
            else:
                st.caption("Feature importance is not available for this model.")
        st.code(plots.report_text(mdl, exp["X_test"], exp["y_test"]))
        st.download_button("Download metrics CSV", results.round(4).to_csv().encode(),
                           "metrics.csv", "text/csv")

# ---------------------------------------------------------------- tab 4
with tab_predict:
    exp = st.session_state.get("exp")
    if exp is None:
        st.info("Train the models first.")
    else:
        st.subheader("Predict potability for a new water sample")
        chosen = st.selectbox("Model to use", list(exp["results"].index), key="pred_model")
        cols = st.columns(3)
        vals = {}
        for i, f in enumerate(FEATURES):
            lo, hi = float(eda[f].min()), float(eda[f].max())
            vals[f] = cols[i % 3].number_input(f, min_value=lo, max_value=hi,
                                               value=float(eda[f].median()))
        if st.button("Predict"):
            x = pd.DataFrame([vals])[FEATURES]
            mdl = exp["models"][chosen]
            p = float(mdl.predict_proba(x)[0, 1])
            st.metric("Probability potable", f"{p:.1%}")
            (st.success if p >= 0.5 else st.error)(
                "Predicted: **Potable**" if p >= 0.5 else "Predicted: **Not potable**")
            st.caption("Educational model only. Do not use it to decide whether real water is safe to drink.")
