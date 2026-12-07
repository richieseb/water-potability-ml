# Water Potability EDA & ML Dashboard

An interactive Streamlit dashboard for cleaning, exploring, visualizing, and classifying water potability (`water_potability.csv`) using a leak-free Scikit-learn pipeline (`SimpleImputer` + `RandomForestClassifier`).

---

## Dataset Overview

* **Source file:** `data/water_potability.csv` (`3,276` samples, `9` physicochemical features, `1` binary target).
* **Target (`Potability`):** `0` = Not Potable (`1,998` samples, `60.99%`), `1` = Potable (`1,278` samples, `39.01%`).
* **Features & Missing Values:**
  * `ph` (`491` missing)
  * `Sulfate` (`781` missing)
  * `Trihalomethanes` (`162` missing)
  * `Hardness`, `Solids`, `Chloramines`, `Conductivity`, `Organic_carbon`, `Turbidity` (`0` missing)

---

## Project Structure

```text
water-potability-dashboard/
├── data/
│   └── water_potability.csv
├── src/
│   ├── __init__.py
│   ├── data_prep.py        # Deduplication, type validation, stratified train/test split
│   ├── model.py            # Median imputation + balanced Random Forest pipeline & metrics
│   └── plots.py            # Missingness, class balance, distributions, CM, feature importance
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
