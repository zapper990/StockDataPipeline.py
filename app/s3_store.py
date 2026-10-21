from __future__ import annotations
from pyspark.sql import functions as F
import os
from datetime import datetime
import logging

# -------------------------------------------------------------------
# Simple logger for S3ParquetStore
# -------------------------------------------------------------------
_logger = logging.getLogger("S3Store")

def _log_s3(msg: str):
    _logger.info(msg)

# Which local folder suffix each dataset uses.
# Layout: <base_dir>/historicDAY1K/, <base_dir>/ta_signalsDAYtest/, etc.
DATASET_SUFFIXES = {
    "testing": "DAYtest",
    "russell_1k": "DAY1K",
}
# Where all pipeline data lives on this machine.
# If running in Docker, this MUST be a mounted volume or data dies with the container.
DEFAULT_BASE_DIR = "/opt/work/spark-data"

class S3ParquetStore:
    """
    Parquet store on the LOCAL filesystem (formerly S3 — name kept to avoid
    touching imports everywhere; rename to ParquetStore in a cleanup pass).

    All paths derive from (base_dir, dataset). No other source of truth.
    """
    def __init__(self, spark, dataset="russell_1k", base_dir=DEFAULT_BASE_DIR):
        if dataset not in DATASET_SUFFIXES:
            raise ValueError(
                f"Unknown dataset '{dataset}'. Valid options: {list(DATASET_SUFFIXES)}"
            )
        suffix = DATASET_SUFFIXES[dataset]

        self.spark = spark
        self.dataset = dataset
        self.base_dir = base_dir
        self.base_dir_uri = f"file://{base_dir.rstrip('/')}"

        base = f"file://{base_dir.rstrip('/')}"
        self.historic   = f"{base}/historic{suffix}/"
        self.ta_signals = f"{base}/ta_signals{suffix}/"
        self.trades     = f"{base}/trades{suffix}/"

        # Make sure the base exists so first-ever writes don't surprise anyone.
        os.makedirs(base_dir, exist_ok=True)

        # dynamic overwrite is required for the "overwrite one year" helpers
        spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

        _log_s3(f"[Store] dataset='{dataset}' -> {base}/*{suffix}/")

    def select_path(self, p=None):
        valid = {
            "historic": self.historic,
            "ta_signals": self.ta_signals,
            "trades": self.trades,
        }

        if p not in valid:
            _log_s3("Not a valid path from selection.")
            return None

        return valid[p]

    # ------------------------------------------------------------------
    # Historic (core) writers
    # ------------------------------------------------------------------
    def storeHistoricO(self, spark_df, path=None):
        """
        Write historical (daily) OHLCV to S3 in Overwrite mode.
        Partition: symbol -> year
        """
        target = path or self.historic
        _assert_df(spark_df)

        sdf = self._prepare_partition_cols(spark_df).coalesce(4)

        _log_s3(f"[Historic Overwrite] Starting overwrite to {target} ...")

        (
            sdf.write
            .mode("overwrite")
            .partitionBy("symbol", "year")  # CHANGED ORDER
            .parquet(target)
        )

        _log_s3(f"[Historic Overwrite] Finished overwrite to {target}")

    def storeHistoricA(self, spark_df, path=None):
        """
        Append historical bars to S3.
        Partition: symbol -> year
        """
        target = path or self.historic
        _assert_df(spark_df)

        # Prepare partition columns (adds 'year')
        sdf = self._prepare_partition_cols(spark_df).coalesce(4)

        _log_s3(f"[Historic Append] Starting append to {target} ...")

        (
            sdf.write
            .mode("append")
            .partitionBy("symbol", "year")  # CHANGED ORDER
            .parquet(target)
        )

        _log_s3(f"[Historic Append] Finished append to {target}")

    # ------------------------------------------------------------------
    # TA writers
    # ------------------------------------------------------------------
    def storeTA_O(self, spark_df, path=None):
        """
        Overwrite TA signals for the selected partition range.
        Partition: symbol -> year
        """
        target = path or self.ta_signals
        _assert_df(spark_df)

        sdf = self._prepare_partition_cols(spark_df).coalesce(4)

        _log_s3(f"[TA Overwrite] Starting overwrite to {target} ...")

        (
            sdf.write
            .mode("overwrite")
            .partitionBy("symbol", "year")  # CHANGED ORDER
            .parquet(target)
        )

        _log_s3(f"[TA Overwrite] Finished overwrite to {target}")

    def storeTA_A(self, spark_df, path=None):
        """
        Append TA features for incremental updates.
        Partition: symbol -> year
        """
        target = path or self.ta_signals
        _assert_df(spark_df)

        sdf = self._prepare_partition_cols(spark_df).coalesce(4)

        _log_s3(f"[TA Append] Starting append to {target} ...")

        (
            sdf.write
            .mode("append")
            .partitionBy("symbol", "year")  # CHANGED ORDER
            .parquet(target)
        )

        _log_s3(f"[TA Append] Finished append to {target}")

    def write_ta_for_year(self, df_ta_year, year: int, path: str | None = None):
        """
        Overwrite TA data for a specific year.

        NOTE: Since partitioning is now symbol -> year, this will overwrite
        the 'year=X' folder INSIDE each symbol folder present in the dataframe.
        """
        target = path or self.ta_signals
        _assert_df(df_ta_year)

        # ensure year column exists & is consistent with timestamp
        sdf = self._prepare_partition_cols(df_ta_year)

        # extra safety: keep only rows for this year
        sdf_year = sdf.filter(F.col("year") == F.lit(int(year))).coalesce(4)

        _log_s3(f"[TA Year Overwrite] Year={year}: starting overwrite to {target} ...")

        (
            sdf_year.write
            .mode("overwrite")  # Dynamic mode replaces the (symbol, year) overlap
            .partitionBy("symbol", "year")  # CHANGED ORDER
            .parquet(target)
        )

        _log_s3(f"[TA Year Overwrite] Year={year}: finished overwrite to {target}")

    # ------------------------------------------------------------------
    # Trades writer
    # ------------------------------------------------------------------
    def write_trades_for_year(self, trades_df, year: int, path=None):
        """
        Overwrite ONLY partitions for (symbol, year, strategy) present in this DF,
        using Spark dynamic partition overwrite.
        Assumes trades_df already has:
          - entry_date as timestamp
          - year column (int) derived from entry_date
          - strategy column (e.g., "StrategyB")
        """
        target = path or self.trades
        _assert_df(trades_df)

        _log_s3(f"[Trades Write] Starting overwrite for year={year} → {target}")

        # If year column isn't present (failsafe), derive it once
        if "year" not in trades_df.columns:
            sdf = trades_df.withColumn("year", F.year(F.col("entry_date").cast("timestamp")))
        else:
            sdf = trades_df

        # Filter to the target year before writing (major efficiency win)
        sdf = sdf.filter(F.col("year") == int(year))

        # Nothing to write? Exit quietly
        if sdf.limit(1).count() == 0:
            _log_s3(f"[Trades Write] No rows for year={year}. Skipping.")
            return

        sdf = sdf.repartition("symbol", "year", "strategy")

        (
            sdf
            .write
            .mode("overwrite")
            .partitionBy("symbol", "year", "strategy")
            .parquet(target)
        )

        _log_s3(f"[Trades Write] Finished overwrite for year={year} → {target}")

    def write_trades_batch(self, trades_df, path=None, files_per_partition=1):
        """
        Fast batch writer.

        Overwrites ONLY the partitions present in trades_df using Spark dynamic partition overwrite.
        Partitions: (symbol, year, strategy)

        Assumes trades_df has:
          - entry_date (date or timestamp)
          - strategy (string)
        Derives:
          - year (int) from entry_date
        """
        target = path or self.trades
        _assert_df(trades_df)

        _log_s3(f"[Trades Write] Starting batch overwrite → {target}")

        # Ensure dynamic overwrite is enabled (critical)
        trades_df.sparkSession.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

        # Ensure year exists (derive once)
        sdf = trades_df
        if "year" not in sdf.columns:
            sdf = sdf.withColumn("year", F.year(F.col("entry_date").cast("timestamp")))

        # Nothing to write? Exit quietly (single cheap action)
        if sdf.limit(1).count() == 0:
            _log_s3("[Trades Write] No rows in batch. Skipping.")
            return

        # Optional: reduce tiny files (tune this)
        # Important: repartition by partition cols so each partition gets grouped nicely.
        sdf = sdf.repartition("symbol", "year", "strategy")

        (
            sdf.write
            .mode("overwrite")  # dynamic overwrite prevents wiping whole dataset
            .partitionBy("symbol", "year", "strategy")
            .parquet(target)
        )

        _log_s3(f"[Trades Write] Finished batch overwrite → {target}")

    # ------------------------------------------------------------------
    # Readers & helpers
    # ------------------------------------------------------------------
    def readBackHistorical(self, path=None):
        """Read S3 data and return a Spark DataFrame."""
        target = path or self.historic
        try:
            df = self.spark.read.parquet(target)
            return df
        except Exception as e:
            _log_s3(f"Failed to read historic data from {target}. Error: {e}")
            raise

    def readBackTA(self, path=None):
        """Read TA parquet table from S3."""
        target = path or self.ta_signals
        try:
            df = self.spark.read.parquet(target)
            return df
        except Exception as e:
            _log_s3(f"Failed to read TA data from {target}. Error: {e}")
            raise

    def readTA_for_year(self, year):
        """
        Reads all TA data for a specific year.

        Updated for symbol/year partitioning. We cannot read a specific
        'year=X' path directly because 'year' is now a sub-folder of 'symbol'.
        We read the root and let Spark prune the partitions.
        """
        target = self.ta_signals
        try:
            # Spark optimization (Partition Pruning) will handle this efficiently
            # as long as the data is partitioned.
            return self.spark.read.parquet(target).filter(F.col("year") == int(year))
        except Exception as e:
            _log_s3(f"Failed to read TA data for year {year}. Error: {e}")
            raise

    def readBackTrades(self, path=None):
        """
        Read back the trades Parquet table from S3.
        """
        target = path or self.trades

        try:
            df = self.spark.read.parquet(target)
            return df
        except Exception as e:
            _log_s3(f"Failed to read trades from {target}. Error: {e}")
            raise

    def _prepare_partition_cols(self, sdf):
        """
        Ensures the dataframe has `year` (and normalized timestamp) required
        for partitioning.
        """
        _assert_df(sdf)
        return (
            sdf
            .withColumn("timestamp", F.col("timestamp").cast("timestamp"))
            .withColumn("year", F.year("timestamp"))
        )

    def year_partition_has_data(self, base_path: str, year: int) -> bool:
        """
        Check whether data exists for a specific year.

        Updated for symbol/year partitioning: We can't check a specific directory.
        We must query the base path.
        """
        try:
            # We use globbing to look for any symbol containing this year
            # Logic: base_path/symbol=*/year={year}
            # This is faster than reading the whole schema if file system supports glob.
            # If standard Spark read is preferred for safety:

            cnt = (
                self.spark.read
                .parquet(base_path)
                .filter(F.col("year") == int(year))
                .limit(1)
                .count()
            )
            return cnt > 0
        except Exception:
            # Path does not exist or is unreadable
            return False


# --- tiny helper ---
def _assert_df(df):
    if df is None:
        raise ValueError("spark_df is None")