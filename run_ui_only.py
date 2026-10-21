import os
from pyspark.sql import SparkSession

from UI_dash import (
    S3HistoricStore_UI,
    StreamManager,
    StockDashboardUI,
)
import pandas as pd


def load_latest_year_tickers(spark, ui_store, file_name="Test Russel List.xlsx"):
    """
    Load tickers from the most recent Russell column in the Excel file.

    We completely ignore S3 here and just mirror the logic used by build_core_data:
    - Excel is in the local `data/` folder.
    - Each column header is a Russell period like '2019-2020'.
    - We take the LAST column as "most recent year" and use its tickers.
    """
    # Same path pattern as build_core_data
    excel_path = os.path.join("data", file_name)

    print(f"[UI] Reading Russell Excel for tickers: {excel_path}")
    df = pd.read_excel(excel_path)

    # Columns are ordered Russell periods; last one is the most recent
    headers = list(df.columns)
    if not headers:
        raise RuntimeError("[UI] Excel file has no columns – cannot load tickers.")

    latest_header = headers[-1]
    print(f"[UI] Latest Russell column in Excel: {latest_header}")

    # Get non-null tickers from that column
    tickers = (
        df[latest_header]
        .dropna()
        .astype(str)
        .tolist()
    )

    # Sort just to keep dropdown nice & predictable
    tickers = sorted(set(tickers))

    print(f"[UI] Loaded {len(tickers)} tickers from Excel column '{latest_header}'")
    return tickers


def main():
    # ------------------------------------------------------------
    # Build Spark Session
    # ------------------------------------------------------------
    os.environ['AWS_ACCESS_KEY_ID'] = "AKIA3ULMC4LDKSGQT5LU"
    os.environ['AWS_SECRET_ACCESS_KEY'] = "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"

    spark = (
        SparkSession.builder
        .appName("StockProject_UI_Only")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
        .config("spark.hadoop.fs.s3a.access.key", os.environ["AWS_ACCESS_KEY_ID"])
        .config("spark.hadoop.fs.s3a.secret.key", os.environ["AWS_SECRET_ACCESS_KEY"])
        .config("spark.hadoop.fs.s3a.endpoint", "s3.us-east-2.amazonaws.com")
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "true")
        .getOrCreate()
    )

    # ------------------------------------------------------------
    # UI Historic Store
    # ------------------------------------------------------------
    ui_store = S3HistoricStore_UI(spark)

    # ------------------------------------------------------------
    # Load TICKERS dynamically from S3 latest year
    # ------------------------------------------------------------
    TICKERS = load_latest_year_tickers(spark, ui_store)

    # ------------------------------------------------------------
    # StreamManager (READ-ONLY mode for UI)
    # ------------------------------------------------------------
    sm = StreamManager(
        tickers=TICKERS,     # <-- This matches your required structure
        feed="iex",
        historic_store=ui_store,
    )

    # ------------------------------------------------------------
    # Build the Dashboard UI
    # ------------------------------------------------------------
    ui = StockDashboardUI(sm)

    print("=============================================")
    print("Dashboard at : http://localhost:8050")
    print("=============================================")
    print("\n[Background] Waiting 10 seconds before starting updates...\n")


    ui.run()   # runs Dash on port 8050


if __name__ == "__main__":
    main()
