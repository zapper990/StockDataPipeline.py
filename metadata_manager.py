import os
import json
import logging
import sys
from pyspark.sql import SparkSession
from pyspark.sql.utils import AnalysisException
from pyspark.sql.functions import (col, lit, current_timestamp, current_date, to_date, count, date_add,
                                   date_sub,dayofweek,when, max as spark_max, min as spark_min,)
from russell_calendar import load_membership_long, header_to_date, DEFAULT_RUSSELL_FILE
from metadata_year_manager import MetadataManagerYear, ManifestMissing



class MetadataManager:
    def __init__(self, spark: SparkSession, s3_store, file_name: str = DEFAULT_RUSSELL_FILE, log_level=logging.INFO):
        self.spark = spark
        self.store = s3_store
        self.file_name = file_name

        self.historic_path = self.store.historic
        self.ta_path = self.store.ta_signals
        self.trades_path = self.store.trades

        # env_suffix is 'DAYtest' or 'DAY1K'
        self.env_suffix = self.historic_path.rstrip("/").split("/")[-1].replace("historic", "")
        self.manifest_path = f"{self.store.base_dir_uri}/_manifest/inventory_{self.env_suffix}.parquet"

        self.year_manager = MetadataManagerYear(spark, s3_store, file_name)

        self.logger = logging.getLogger("MetadataManager")

    def save_inventory(self, df):
        """Saves machine-readable parquet to S3 and human-readable JSON to local disk."""
        # 1. Save machine copy to S3 for the 'Fast Path'
        self.logger.info(f"Saving Manifest to S3: {self.manifest_path}...")
        df.write.mode("overwrite").parquet(self.manifest_path)

        # 2. Save human-readable copy to local 'metadata_reports' folder
        try:
            # === NEW: Dedicated Local Folder Logic ===
            output_dir = "metadata_reports"
            os.makedirs(output_dir, exist_ok=True)

            # Environment-aware local filename
            local_filename = f"inventory_{self.env_suffix}.json"
            full_local_path = os.path.join(output_dir, local_filename)
            # ==========================================

            # Pull data to local machine (Driver)
            pdf = df.sort("symbol").toPandas()

            # Convert timestamps to strings for JSON compatibility
            if "last_historic_ts" in pdf.columns:
                pdf["last_historic_ts"] = pdf["last_historic_ts"].astype(str)
            if "last_ta_ts" in pdf.columns:
                pdf["last_ta_ts"] = pdf["last_ta_ts"].astype(str)

            data = pdf.to_dict(orient="records")

            with open(full_local_path, "w") as f:
                json.dump(data, f, indent=4, default=str)

            self.logger.info(f"Local environment report saved to: {full_local_path}")

        except Exception as e:
            self.logger.warning(f"Could not save local JSON report: {e}")

    # Add this inside the MetadataManager class in metadata_manager.py

    def reconcile_inventory(self, refresh_yearly=True):
        ...
        # Yearly manifest FIRST — our NEEDS_BACKFILL statuses are only as fresh
        # as the snapshot we read. refresh_yearly=False skips the extra historic
        # scan when you know the yearly side hasn't moved (fast iteration/tests).
        if refresh_yearly:
            yearly_df = self.year_manager.reconcile_inventory()  # returns cached df
            gap_summary = self._load_yearly_gaps(yearly_df)
        else:
            gap_summary = self._load_yearly_gaps()
        self.logger.info("STARTING DEEP QUALITY CHECK (Dual-Scan Reconciliation)...")

        # Last COMPLETED trading day — never today, since today's daily bar
        # doesn't exist until after market close.
        # dayofweek: 1=Sun, 2=Mon, ... 6=Fri, 7=Sat
        last_trading_day = (
            when(dayofweek(current_date()) == 1, date_sub(current_date(), 2))  # Sunday   -> Friday
            .when(dayofweek(current_date()) == 2, date_sub(current_date(), 3))  # Monday   -> Friday
            .when(dayofweek(current_date()) == 7, date_sub(current_date(), 1))  # Saturday -> Friday
            .otherwise(date_sub(current_date(), 1))  # Tue-Fri  -> yesterday
        )


        # 1. Scan Historic Data (Input)
        try:
            historic_df = self.store.readBackHistorical() \
                .groupBy("symbol") \
                .agg(
                spark_max("timestamp").alias("last_historic_ts"),
                spark_min("timestamp").alias("first_historic_ts")
            )
        except Exception:
            historic_df = self.spark.createDataFrame(
                [], schema="symbol string, last_historic_ts timestamp, first_historic_ts timestamp"
            )

        # 2. Scan TA Data (Output)
        try:
            ta_df = self.store.readBackTA() \
                .groupBy("symbol") \
                .agg(
                spark_max("timestamp").alias("last_ta_ts")
            )
        except Exception:
            ta_df = self.spark.createDataFrame(
                [], schema="symbol string, last_ta_ts timestamp"
            )

        # 3. Scan Trades Data (Output)
        try:
            trades_df = self.store.readBackTrades() \
                .groupBy("symbol") \
                .agg(
                spark_max("timestamp").alias("last_trades_ts")
            )
        except Exception:
            trades_df = self.spark.createDataFrame(
                [], schema="symbol string, last_trades_ts timestamp"
            )

        # 4. Load Russell membership (Input)
        # The Excel file defines who we OWE data to. A ticker is "current" if it
        # appears in the latest period column; first_membership_start anchors the
        # NEEDS_BACKFILL coverage check. Rename ticker -> symbol to match S3 keys.
        membership_pd = load_membership_long(self.file_name)
        latest_header = membership_pd.loc[
            membership_pd["period_start"].idxmax(), "period"
        ]  # compare by label, not end date — the clamp shifts end daily
        membership_pd["is_current"] = membership_pd["period"] == latest_header

        membership_agg = (self.spark.createDataFrame(membership_pd)
                          .withColumn("period_start", to_date(col("period_start")))
                          .withColumn("period_end", to_date(col("period_end")))
                          .groupBy("ticker")
                          .agg(spark_max("is_current").alias("is_current_member"),
                               spark_min("period_start").alias("first_membership_start"),
                               spark_max("period_end").alias("last_membership_end"))
                          .withColumnRenamed("ticker", "symbol"))

        # 5. Join all sources into one frame per symbol
        # full outer join for membership: keeps Excel-only tickers (=> NEEDS_KERNEL)
        # and scan-only tickers (null is_current_member => UNTRACKED).
        inventory = historic_df.join(ta_df, on="symbol", how="outer")
        inventory = inventory.join(trades_df, on="symbol", how="outer")
        inventory = inventory.join(membership_agg, on="symbol", how="full_outer")
        inventory = inventory.join(gap_summary, on="symbol", how="left")

        # 6. Carry attempt stamps forward from the previous manifest
        # last_attempted_ts is written by the Updater after each fetch attempt.
        # We materialize via pandas because we're about to OVERWRITE this same
        # S3 path — a lazy read here would be destroyed by our own write.
        # First run / pre-upgrade manifest: column absent => stub null, which
        # disables the UNAVAILABLE status until the Updater starts stamping.
        try:
            prev = self.spark.read.parquet(self.manifest_path)
            if "last_attempted_ts" in prev.columns:
                prev_attempts = (prev
                                 .select("symbol", "last_attempted_ts")
                                 .toPandas())  # materialize NOW, breaking lineage to S3
                inventory = inventory.join(
                    self.spark.createDataFrame(prev_attempts),
                    on="symbol", how="left")
            else:
                inventory = inventory.withColumn(
                    "last_attempted_ts", lit(None).cast("timestamp"))
        except Exception:
            inventory = inventory.withColumn(
                "last_attempted_ts", lit(None).cast("timestamp"))

        final_inventory = inventory \
            .withColumn("last_reconciled", current_timestamp()) \
            .withColumn("status",
                        # --- membership gate 1 ---
                        when(col("is_current_member").isNull(), lit("UNTRACKED"))
                        # --- builder territory ---

                        .when(col("last_historic_ts").isNull(), lit("NEEDS_KERNEL"))  # Builder  - NO Data
                        .when(col("gap_years").isNotNull(), lit("NEEDS_BACKFILL"))
                        # --- membership gate 2--- IF its not currently a member don't update
                        # --- membership gate 2: former members exit updater territory here,
                        #     but their TA debt is still classified ---
                        # To be clear INACTIVE is not a currently active member of Russel list, so does not need to be kept up to date
                        .when((col("is_current_member") == False) & col("last_ta_ts").isNull(),
                              lit("INACTIVE_PENDING_TA"))
                        .when((col("is_current_member") == False) &
                              (col("last_historic_ts") > col("last_ta_ts")),
                              lit("INACTIVE_STALE_TA"))
                        .when(col("is_current_member") == False, lit("INACTIVE"))  # HS + TA both complete: terminal
                        # --- updater territory ---
                        .when((to_date(col("last_historic_ts")) < last_trading_day) &
                              col("last_attempted_ts").isNotNull() &
                              (to_date(col("last_attempted_ts")) >= last_trading_day),
                              lit("UNAVAILABLE"))
                        .when(to_date(col("last_historic_ts")) < last_trading_day,
                              lit("UPDATE_NEEDED_HS"))
                        # --- TA territory ---
                        .when(col("last_ta_ts").isNull(), lit("PENDING_TA"))
                        .when(col("last_historic_ts") > col("last_ta_ts"),
                              lit("UPDATE_NEEDED_TA"))
                        .otherwise(lit("SYNCED"))
                        )
        # Adds specificity to   KERNELS AND BACKFILLS
        final_inventory = final_inventory \
            .withColumn("fill_start",
                        when(col("status") == "NEEDS_BACKFILL",
                             col("earliest_gap_start"))  # informational span only
                        .when(col("status") == "NEEDS_KERNEL",
                              col("first_membership_start"))) \
            .withColumn("fill_end",
                        when(col("status") == "NEEDS_BACKFILL",
                             col("latest_gap_end"))  # informational span only
                        .when((col("status") == "NEEDS_KERNEL") &
                              (col("is_current_member") == True),
                              lit(last_trading_day))
                        .when(col("status") == "NEEDS_KERNEL",
                              col("last_membership_end")))

        # 7. Cache — final_inventory is consumed three times below (S3 write,
        # JSON report, status counts); without cache each one re-scans S3.
        final_inventory = final_inventory.cache()

        # 8. Save results (S3 parquet manifest + local JSON report)
        self.save_inventory(final_inventory)
        self.logger.info("Reconciliation Complete.")

        # 9. Log status distribution — SYNCED first, then working backwards
        # through the pipeline; totals let you watch convergence run over run.
        status_counts = {row["status"]: row["count"]
                         for row in final_inventory.groupBy("status").count().collect()}
        total = sum(status_counts.values())

        report_order = ["SYNCED", "UPDATE_NEEDED_TA", "PENDING_TA",
                        "UPDATE_NEEDED_HS", "UNAVAILABLE",
                        "NEEDS_BACKFILL", "NEEDS_KERNEL",
                "INACTIVE_PENDING_TA", "INACTIVE_STALE_TA", "INACTIVE",
                "UNTRACKED"]

        self.logger.info(f"Status breakdown ({total} tickers total):")
        for status in report_order:
            n = status_counts.get(status, 0)
            self.logger.info(f"  {status:<18} {n:>6} / {total}")

        # Safety net: statuses the chain produced that we didn't expect
        for status in status_counts:
            if status not in report_order:
                self.logger.warning(f"  UNEXPECTED STATUS {status}: {status_counts[status]}")

        return final_inventory

    def load_inventory(self):
        """
        FAST MODE: Reads the existing inventory file from S3.
        Used by builders to skip unnecessary S3 scans.
        """
        self.logger.info(f"Attempting to load Fast Inventory from {self.manifest_path}...")
        try:
            # We return the Parquet dataframe from S3
            return self.spark.read.parquet(self.manifest_path)
        except Exception as e:
            self.logger.warning(f"Fast Inventory load failed ({e}). This is normal for first production run.")
            # Let the caller know we need to fall back to a manual scan
            raise AttributeError("Manifest file not found or unreadable.")

    def update_stamps(self, updates_pd):
        """
        Targeted write-back: merge new timestamp facts for specific symbols
        into the manifest WITHOUT an S3 rescan or full reconcile.

        updates_pd: pandas DataFrame with 'symbol' plus any of:
            last_historic_ts, last_attempted_ts, last_ta_ts, first_historic_ts
        Status is NOT touched here — it re-derives on next reconcile.
        """
        current_pd = self.spark.read.parquet(self.manifest_path).toPandas()
        # ^ materialize NOW — we overwrite this same path below

        current_pd = current_pd.set_index("symbol")
        updates_pd = updates_pd.set_index("symbol")

        for column in updates_pd.columns:
            if column in current_pd.columns:
                current_pd[column].update(updates_pd[column])  # only non-null wins

        merged = self.spark.createDataFrame(current_pd.reset_index())
        self.save_inventory(merged)
        self.logger.info("Metadata Timestamps for last update atempt complete.")


    # _load_yearly_gaps becomes:
    def _load_yearly_gaps(self, yearly=None):
        try:
            actionable = self.year_manager.actionable_rows(yearly)  # None -> loads from S3
        except ManifestMissing:  # load_inventory raises this when manifest missing
            self.logger.warning(
                "Yearly manifest missing — NEEDS_BACKFILL detection disabled "
                "until the yearly reconcile has run at least once.")
            return self.spark.createDataFrame(
                [], schema="symbol string, gap_years int, "
                           "earliest_gap_start date, latest_gap_end date")

        return (actionable.groupBy("symbol")
                .agg(count("*").alias("gap_years"),
                     spark_min("fill_start").alias("earliest_gap_start"),
                     spark_max("fill_end").alias("latest_gap_end")))

