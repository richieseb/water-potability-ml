import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import FEATURE_COLS, load_and_clean_data, split_dataset
from src.plots import (
    plot_all_features_boxplots,
    plot_confusion_comparison,
    plot_eda_overview,
    plot_missing_values,
    plot_rf_feature_importance,
    plot_single_feature_dist,
    plot_turbidity_and_corr,
)

st.set_page_config(page_title="Water Potability ML Dashboard", layout="wide")
st.title("Water Potability — Cleaning, Visualizations & ML")

n_trees = st.sidebar.slider("Random Forest Trees", 50, 400, 200, 50)

df = load_and_clean_data("data/water_potability.csv")
X_train, X_test, y_train, y_test = split_dataset(df)

lr_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
rf_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=-1)),
])

lr_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

rf_pred = rf_pipe.predict(X_test)
rf_prob = rf_pipe.predict_proba(X_test)[:, 1]
cm_lr = confusion_matrix(y_test, lr_pipe.predict(X_test))
cm_rf = confusion_matrix(y_test, rf_pred)
fi = pd.Series(
    rf_pipe.named_steps["clf"].feature_importances_, index=X_train.columns
).sort_values(ascending=False)

tab_eda, tab_model, tab_predict = st.tabs(
    ["EDA Visualizations", "Model Comparison & Importance", "Interactive Prediction"]
)

with tab_eda:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Samples", len(df))
    k2.metric("Not Safe (0)", int((df["Potability"] == 0).sum()))
    k3.metric("Safe (1)", int((df["Potability"] == 1).sum()))
    k4.metric("Total Missing Cells", int(df.isnull().sum().sum()))

    st.subheader("1. Class Balance & pH vs. WHO Range")
    st.pyplot(plot_eda_overview(df), use_container_width=True)

    st.subheader("2. Turbidity Distribution & Feature Correlation Matrix")
    st.pyplot(plot_turbidity_and_corr(df), use_container_width=True)

    st.subheader("3. Missing Values & Summary Statistics")
    col_m1, col_m2 = st.columns([1, 1.4])
    with col_m1:
        st.pyplot(plot_missing_values(df), use_container_width=True)
    with col_m2:
        summary_df = df.describe().T[["count", "mean", "std", "min", "50%", "max"]].copy()
        summary_df["missing"] = df.isnull().sum().reindex(summary_df.index)
        st.dataframe(summary_df.round(3), use_container_width=True)

    st.subheader("4. All Water-Quality Parameters by Potability (Boxplots)")
    st.pyplot(plot_all_features_boxplots(df, FEATURE_COLS), use_container_width=True)

    st.subheader("5. Interactive Feature Deep Dive")
    selected_feat = st.selectbox("Select Parameter", FEATURE_COLS, key="eda_feat_select")
    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        st.pyplot(plot_single_feature_dist(df, selected_feat), use_container_width=True)
    with c_right:
        st.markdown("**Group Medians by Potability**")
        grp_stats = df.groupby("Potability")[selected_feat].agg(["count", "mean", "median", "std", "min", "max"])
        grp_stats.index = ["Not Safe (0)", "Safe (1)"]
        st.dataframe(grp_stats.round(3), use_container_width=True)

with tab_model:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RF Accuracy", f"{accuracy_score(y_test, rf_pred):.4f}")
    m2.metric("RF ROC-AUC", f"{roc_auc_score(y_test, rf_prob):.4f}")
    m3.metric("RF Precision", f"{precision_score(y_test, rf_pred, zero_division=0):.4f}")
    m4.metric("RF Recall", f"{recall_score(y_test, rf_pred, zero_division=0):.4f}")

    st.pyplot(plot_confusion_comparison(cm_lr, cm_rf), use_container_width=True)
    st.pyplot(plot_rf_feature_importance(fi), use_container_width=True)

with tab_predict:
    medians = X_train.median()
    inputs = {}
    cols = st.columns(3)
    for idx, feat in enumerate(FEATURE_COLS):
        with cols[idx % 3]:
            inputs[feat] = st.number_input(
                feat, value=float(round(medians[feat], 4)), step=0.1
            )
    sample_df = pd.DataFrame([inputs])
    prob = float(rf_pipe.predict_proba(sample_df)[0, 1])
    pred = int(rf_pipe.predict(sample_df)[0])
    st.write(
        f"**Prediction:** {'Safe (1)' if pred == 1 else 'Not Safe (0)'} | "
        f"**Probability:** `{prob:.2%}`"
    )
