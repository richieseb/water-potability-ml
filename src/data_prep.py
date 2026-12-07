from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COL = "Potability"


def load_and_clean_data(csv_path: str | Path = "data/water_potability.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path).drop_duplicates().copy()
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").dropna().astype(int)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    return df


def split_dataset(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
