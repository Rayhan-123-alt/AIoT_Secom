from pathlib import Path

from .utils import (
    load_data,
    profile_data,
    drop_missing_columns,
    impute_missing,
    remove_low_variance,
    handle_outliers_iqr,
    scale_features,
    save_data
)


def main() -> None:
    """
    Main preprocessing pipeline for SECOM dataset.
    """

    print("=" * 50)
    print("SECOM DATA PREPROCESSING PIPELINE")
    print("=" * 50)

    # Base directory (project root)
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Paths
    raw_data_path = BASE_DIR / "data" / "raw" / "secom.data"
    raw_label_path = BASE_DIR / "data" / "raw" / "secom_labels.data"

    processed_path = BASE_DIR / "data" / "processed" / "secom_clean.csv"
    streaming_path = BASE_DIR / "data" / "streaming_simulation" / "secom_stream.csv"

    # 1. Load Data
    df = load_data(raw_data_path, raw_label_path)

    # 2. Profiling
    profile_data(df)

    # 3. Drop Missing Columns
    df = drop_missing_columns(df, threshold=0.5)

    # 4. Impute Missing
    df = impute_missing(df)

    # 5. Remove Low Variance
    df = remove_low_variance(df, threshold=0.01)

    # 6. Handle Outliers
    df = handle_outliers_iqr(df)

    # 7. Scaling
    df = scale_features(df)

    print(f"[INFO] Final dataset shape: {df.shape}")

    # 8. Save Outputs
    save_data(df, processed_path)

    # Streaming simulation (shuffle optional)
    df_stream = df.sample(frac=1, random_state=42).reset_index(drop=True)
    save_data(df_stream, streaming_path)

    print("\n[INFO] Pipeline completed successfully!")


if __name__ == "__main__":
    main()