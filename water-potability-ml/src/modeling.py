"""Model definitions, training and evaluation."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data_cleaning import FEATURES, TARGET


def _pipe(clf, scale: bool = True) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def get_models(seed: int = 42) -> dict[str, Pipeline]:
    """Candidate models. class_weight='balanced' is used where supported because
    the classes are imbalanced (~61% not potable / ~39% potable)."""
    return {
        "Logistic Regression": _pipe(LogisticRegression(class_weight="balanced", max_iter=1000)),
        "KNN": _pipe(KNeighborsClassifier(n_neighbors=7)),
        "SVM (RBF)": _pipe(SVC(class_weight="balanced", probability=True, random_state=seed)),
        "Decision Tree": _pipe(DecisionTreeClassifier(max_depth=6, class_weight="balanced",
                                                      random_state=seed), scale=False),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                      n_jobs=-1, random_state=seed), scale=False),
        "Gradient Boosting": _pipe(GradientBoostingClassifier(random_state=seed), scale=False),
    }


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def evaluate(model, X_test, y_test) -> dict:
    """Metrics for the positive class (Potability = 1)."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "PR-AUC": average_precision_score(y_test, y_proba),
    }


def tune_random_forest(X_train, y_train, seed: int = 42) -> Pipeline:
    """Small grid search optimising F1 with stratified 5-fold CV (training data only)."""
    grid = {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_leaf": [1, 3, 5],
    }
    base = _pipe(RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed),
                 scale=False)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(base, grid, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_


def run_experiment(df: pd.DataFrame, model_names=None, test_size: float = 0.2,
                   seed: int = 42, tune_rf: bool = False) -> dict:
    """Train the chosen models and return everything the UI / CLI needs."""
    X_train, X_test, y_train, y_test = split_data(df, test_size, seed)
    models = get_models(seed)
    if model_names:
        models = {k: v for k, v in models.items() if k in model_names}
    if tune_rf and "Random Forest" in models:
        models["Random Forest"] = tune_random_forest(X_train, y_train, seed)

    fitted, rows = {}, []
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        rows.append({"Model": name, **evaluate(model, X_test, y_test)})

    results = pd.DataFrame(rows).set_index("Model").sort_values("F1", ascending=False)
    return {"results": results, "models": fitted, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test}
