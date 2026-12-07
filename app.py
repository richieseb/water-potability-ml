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
    plot_confusion_comparison,
    plot_eda_overview,
    plot_rf_feature_importance,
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
    st.pyplot(plot_eda_overview(df), use_container_width=True)
    st.pyplot(plot_turbidity_and_corr(df), use_container_width=True)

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
