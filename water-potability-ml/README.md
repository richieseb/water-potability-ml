# 💧 Water Potability Prediction

End-to-end machine-learning project on the Kaggle **Water Potability** dataset: data cleaning, model training, evaluation with **Recall and F1-score**, visualisations, and an interactive **Streamlit** app.

## Problem
Predict whether a water sample is **potable (1)** or **not potable (0)** from 9 physico-chemical measurements.
The classes are imbalanced (~61% not potable / ~39% potable), so accuracy alone is misleading. Models are compared mainly on **Recall** and **F1** of the potable class, alongside Precision, ROC-AUC and PR-AUC.

## Features
- **Data cleaning**: duplicate removal, invalid-value handling (pH outside 0-14, negative measurements set to missing), optional IQR outlier capping, and missing-value report (`ph`, `Sulfate`, `Trihalomethanes` have missing values).
- **Leak-free preprocessing**: median imputation and scaling live inside a scikit-learn `Pipeline`, fitted on the training split only.
- **Models**: Logistic Regression, KNN, SVM (RBF), Decision Tree, Random Forest, Gradient Boosting (`class_weight="balanced"` where supported). Optional Random Forest grid search optimising F1.
- **Visualisations**: class distribution, missing values, correlation heatmap, feature distributions, boxplots, Precision/Recall/F1 comparison, confusion matrix, ROC and PR curves, feature importance.
- **Streamlit app** with upload, cleaning summary, EDA, model comparison, and single-sample prediction.

## Project structure
```
water-potability-ml/
├── app.py               # Streamlit app
├── train.py             # CLI pipeline: clean -> train -> evaluate -> save figures/metrics/model
├── requirements.txt
├── src/
│   ├── data_cleaning.py # loading, missing report, cleaning
│   ├── modeling.py      # models, split, evaluation, tuning
│   └── plots.py         # all figures
├── data/                # put water_potability.csv here (not committed)
└── outputs/             # generated metrics.csv, figures/, best_model.joblib
```

## Setup
```bash
git clone https://github.com/<your-username>/water-potability-ml.git
cd water-potability-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Download `water_potability.csv` from Kaggle and place it at `data/water_potability.csv` (see `data/README.md`).

## Usage
**Streamlit app**
```bash
streamlit run app.py
```
**Command line** (saves `outputs/metrics.csv`, `outputs/figures/*.png`, `outputs/best_model.joblib`)
```bash
python train.py --data data/water_potability.csv
python train.py --tune               # also grid-search the Random Forest
python train.py --no-cap-outliers    # skip IQR capping
```

## Results
Fill in after running on your machine (`outputs/metrics.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
|       |          |           |        |    |         |

## Notes
- Metrics are computed on a stratified hold-out test set (default 20%, seed 42) for the positive class (`Potability = 1`).
- Outlier capping uses IQR bounds from the full cleaned dataset (a mild form of leakage); disable it with `--no-cap-outliers` or the sidebar checkbox if you want strictly train-only preprocessing.
- This dataset is known to be hard: expect modest scores (F1 for the potable class is typically well below 0.7). Report them honestly rather than chasing accuracy.
- Educational project only. Predictions must not be used to judge whether real drinking water is safe.

## License
MIT (add a `LICENSE` file if you want to publish under it).
