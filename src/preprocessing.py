"""Data loading and preprocessing utilities."""

from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'. Download CC GENERAL.csv "
            "from Kaggle and place it in the data folder."
        )
    return pd.read_csv(dataset_path)


def prepare_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    if "CUST_ID" not in dataframe.columns:
        raise ValueError("The dataset must contain the CUST_ID column.")
    features = dataframe.drop(columns=["CUST_ID"]).copy()
    imputer = SimpleImputer(strategy="median")
    imputed_values = imputer.fit_transform(features)
    imputed = pd.DataFrame(imputed_values, columns=features.columns, index=features.index)
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(imputed)
    scaled = pd.DataFrame(scaled_values, columns=features.columns, index=features.index)
    return imputed, scaled, scaler


def missing_value_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    counts = dataframe.isna().sum()
    percentages = dataframe.isna().mean().mul(100)
    return pd.DataFrame(
        {"missing_count": counts, "missing_percentage": percentages}
    )
