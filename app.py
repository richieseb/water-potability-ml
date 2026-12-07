import pandas as pd
import streamlit as st

from src.data_prep import FEATURE_COLS, load_and_clean_data, split_dataset
from src.model import train_and_evaluate
from src.plots import (
    plot_class_balance,
    plot_confusion_and_importance,
    plot_feature_by_potability,
    plot_missing_values,
)

st.set_page_config(page_title="Water Potability ML Dashboard", layout="wide")
st.title("Water Potability EDA & Random Forest Dashboard")

df = load_and_clean_data("data/water_potability.csv")
X_train, X_test, y_train, y_test = split_dataset(df)

n_trees = st.sidebar.slider("Random Forest Trees", min_value=50, max_value=400, value=200, step=50)
results = train_and_evaluate(X_train, X_test, y_train, y_test, n_estimators=n_trees)

tab_eda, tab_model, tab_predict = st.tabs(
    ["Data Cleaning & Visualizations", "Model Evaluation", "Interactive Prediction"]
)

with tab_eda:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (Cleaned)", len(df))
    c2.metric("Missing Cells", int(df.isnull().sum().sum()))
    c3.metric("Potable Ratio (1)", f"{df['Potability'].mean():.2%}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.pyplot(plot_missing_values(df))
    with col_b:
        st.pyplot(plot_class_balance(df))

    selected_feat = st.selectbox("Inspect Water Quality Feature", FEATURE_COLS)
    st.pyplot(plot_feature_by_potability(df, selected_feat))

with tab_model:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{results['accuracy']:.4f}")
    m2.metric("ROC-AUC", f"{results['roc_auc']:.4f}")
    m3.metric("Precision (Potable)", f"{results['precision']:.4f}")
    m4.metric("Recall (Potable)", f"{results['recall']:.4f}")
    st.pyplot(plot_confusion_and_importance(results["confusion_matrix"], results["feature_importances"]))

with tab_predict:
    st.subheader("Simulate Water Sample Prediction")
    medians = X_train.median()
    inputs = {}
    cols = st.columns(3)
    for idx, feat in enumerate(FEATURE_COLS):
        with cols[idx % 3]:
            inputs[feat] = st.number_input(
                feat,
                value=float(round(medians[feat], 4)),
                step=0.1,
            )
    sample_df = pd.DataFrame([inputs])
    prob = float(results["pipeline"].predict_proba(sample_df)[0, 1])
    pred = int(results["pipeline"].predict(sample_df)[0])
    st.write(f"**Predicted Class:** {'Potable (1)' if pred == 1 else 'Not Potable (0)'} | **Potability Probability:** `{prob:.2%}`")
