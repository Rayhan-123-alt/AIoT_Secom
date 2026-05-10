from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(
    data_path: Path,
    label_path: Path
) -> pd.DataFrame:
    """
    Load SECOM dataset and merge with labels.
    """
    print("[INFO] Loading dataset...")

    # Load feature data
    df = pd.read_csv(
        data_path,
        sep=r"\s+",
        header=None,
        engine="python"
    )

    # Load labels (only first column = label)
    labels = pd.read_csv(
        label_path,
        sep=r"\s+",
        header=None,
        usecols=[0]
    )

    # Assign column names
    df.columns = [f"feature_{i}" for i in range(df.shape[1])]
    labels.columns = ["label"]

    # Combine
    df = pd.concat([df, labels], axis=1)

    print(f"[INFO] Data shape: {df.shape}")
    return df


def profile_data(df: pd.DataFrame) -> None:
    """
    Print missing value summary.
    """
    print("\n[INFO] Data Profiling...")

    missing_count = df.isna().sum()
    missing_percent = (missing_count / len(df)) * 100

    summary = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percent": missing_percent
    })

    print(summary.sort_values(by="missing_percent", ascending=False).head(10))
    print("[INFO] Profiling completed.\n")


def drop_missing_columns(
    df: pd.DataFrame,
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Drop columns with missing percentage above threshold.
    """
    print("[INFO] Dropping columns with too many missing values...")

    missing_ratio = df.isna().mean()
    cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()

    df = df.drop(columns=cols_to_drop)

    print(f"[INFO] Dropped {len(cols_to_drop)} columns.")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values with column mean.
    """
    print("[INFO] Imputing missing values with mean...")

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())

    return df


def remove_low_variance(
    df: pd.DataFrame,
    threshold: float = 0.01
) -> pd.DataFrame:
    """
    Remove constant and low variance features.
    """
    print("[INFO] Removing low variance features...")

    features = df.drop(columns=["label"])
    variances = features.var()

    cols_to_keep = variances[variances >= threshold].index.tolist()

    removed = len(features.columns) - len(cols_to_keep)
    print(f"[INFO] Removed {removed} low-variance features.")

    df = df[cols_to_keep + ["label"]]

    return df


def handle_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip outliers using IQR method.
    """
    print("[INFO] Handling outliers with IQR clipping...")

    features = df.drop(columns=["label"])

    Q1 = features.quantile(0.25)
    Q3 = features.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    clipped = features.clip(lower=lower_bound, upper=upper_bound, axis=1)

    df[features.columns] = clipped

    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply StandardScaler to features only.
    """
    print("[INFO] Scaling features with StandardScaler...")

    features = df.drop(columns=["label"])
    scaler = StandardScaler()

    scaled_array = scaler.fit_transform(features)

    scaled_df = pd.DataFrame(
        scaled_array,
        columns=features.columns,
        index=df.index
    )

    scaled_df["label"] = df["label"].values

    return scaled_df


def save_data(df: pd.DataFrame, output_path: Path) -> None:
    """
    Save DataFrame to CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"[INFO] Saved: {output_path}")