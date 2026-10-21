import os
import json
import logging
from pyspark.sql import SparkSession
from pyspark.sql.utils import AnalysisException
from pyspark.sql.functions import (col, lit, current_timestamp, to_date, date_add,
                                   date_sub, when, count,
                                   max as spark_max, min as spark_min)
from russell_calendar import load_membership_long, DEFAULT_RUSSELL_FILE

class ManifestMissing(Exception):
    """Yearly manifest hasn't been built yet — distinct from code bugs,
    which must NOT be swallowed by missing-manifest fallbacks."""




class MetadataManagerYear:
    """
    Year-grain manifest: one row per (symbol, header_year membership window).
    Answers 'WHICH years does this ticker need?' — the builder/backfiller's
    work list. The symbol-grain MetadataManager remains authoritative for
    updater and TA work; reconciler_dispatch must not cross the streams.
    """

    def __init__(self, spark: SparkSession, s3_store, file_name: str = DEFAULT_RUSSELL_FILE, log_level=logging.INFO):
        self.spark = spark
        self.store = s3_store
        self.file_name = file_name

        self.historic_path = self.store.historic

        # env_suffix is 'DAYtest' or 'DAY1K'
        self.env_suffix = self.historic_path.rstrip("/").split("/")[-1].replace("historic", "")
        self.manifest_path = f"{self.store.base_dir_uri}/_manifest_year/inventory_{self.env_suffix}.parquet"

        self.logger = logging.getLogger("MetadataManagerYear")

    # ------------------------------------------------------------------ #
    # Shared ingredients                                                 #
    # ------------------------------------------------------------------ #

    def _load_membership(self):
        """Excel -> Spark, one row per (symbol, membership window), typed dates.

        This read our excel file of Russel year membership data, year by year.
        Returns as a spark data frame.
        """
        membership_pd = load_membership_long(self.file_name)
        return (self.spark.createDataFrame(membership_pd)
                .withColumn("period_start", to_date(col("period_start")))
                .withColumn("period_end", to_date(col("period_end")))
                .withColumnRenamed("ticker", "symbol")
                .withColumnRenamed("period", "header_year"))

    def _load_bars(self, tickers=None):
        """Historic scan reduced to (symbol, bar_date). Optionally filtered.

        This read our saved Historic data.

        """
        try:
            bars = (self.store.readBackHistorical()
                    .select("symbol", to_date(col("timestamp")).alias("bar_date")))
            if tickers is not None:
                bars = bars.filter(col("symbol").isin(tickers))
            return bars
        except AnalysisException as e:
            if "Path does not exist" not in str(e) and "PATH_NOT_FOUND" not in str(e):
                raise  # real problem — don't fake an empty store
            self.logger.warning(f"No historic data found ({e}). Treating store as empty.")
            return self.spark.createDataFrame([], schema="symbol string, bar_date date")

    def _derive(self, membership, bars):
        """
        The whole point of this manifest: aggregate bars WITHIN each
        membership window (range join), not globally per symbol. A ticker
        with 2018-2023 data but a 2020 hole gets NEEDS_DATA on exactly
        the 2020 row — global min/max can't see that.
        """
        # Current period's period_end clamps to calendar yesterday (russell_calendar.
        # header_to_date). With the 7-day grace, a fresh current-year row reads SYNCED;
        # PARTIAL_TAIL on the current year therefore means ">1 week stale" — excused
        # from backfill downstream (actionable_rows), owned by the top-level updater.

        coverage = (bars # What historic data each ticker in each Russel year has. What is covered.
                    .join(membership.select("symbol", "header_year",
                                            "period_start", "period_end"), # Join yearly mebership to historic data.
                          on="symbol")
                    .filter(col("bar_date").between(col("period_start"),
                                                    col("period_end")))   # keep bars inside their window
                    .groupBy("symbol", "header_year")
                    .agg(spark_min("bar_date").alias("first_bar_in_window"),
                         spark_max("bar_date").alias("last_bar_in_window"),
                         count("*").alias("bars_in_window")))

        inventory = membership.join(coverage,
                                    on=["symbol", "header_year"], how="left") #a left join back to membership so that
                                                                            # symbol-years with zero coverage still get a row

        # 7-day grace on both edges absorbs weekends/holidays at window
        # boundaries (July 1 + July 4th; June 30 on a weekend).
        inventory = inventory.withColumn(
            "status",
            when(col("bars_in_window").isNull(), lit("NEEDS_DATA"))
            .when(col("first_bar_in_window") > date_add(col("period_start"), 7),
                  lit("PARTIAL_HEAD"))
            .when(col("last_bar_in_window") < date_sub(col("period_end"), 7),
                  lit("PARTIAL_TAIL"))
            .otherwise(lit("SYNCED")))

        # Bounded download range per row — dispatcher reads, never computes.
        # A row that is BOTH head- and tail-partial reports head first;
        # the tail surfaces on the next reconcile. Converges in two passes.
        inventory = (inventory
            .withColumn("fill_start",
                        when(col("status").isin("NEEDS_DATA", "PARTIAL_HEAD"),
                             col("period_start"))
                        .when(col("status") == "PARTIAL_TAIL",
                              date_add(col("last_bar_in_window"), 1)))
            .withColumn("fill_end",
                        when(col("status") == "PARTIAL_HEAD",
                             date_sub(col("first_bar_in_window"), 1))
                        .when(col("status").isin("NEEDS_DATA", "PARTIAL_TAIL"),
                              col("period_end")))
            .withColumn("last_reconciled", current_timestamp()))

        return inventory

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #

    def reconcile_inventory(self):
        """Full rebuild: Excel + full historic scan -> manifest. Cheap enough
        (one range join, no per-year loop) that it's the default path."""
        self.logger.info("YEARLY RECONCILE STARTED (full rebuild)...")

        final_df = self._derive(self._load_membership(), self._load_bars())
        final_df = final_df.cache()

        self.save_inventory(final_df)
        self._log_status_counts(final_df)
        return final_df

    def reconcile_tickers(self, tickers):
        """
        Targeted refresh: recompute rows for specific tickers only,
        splice them into the existing manifest.
        """
        if isinstance(tickers, str):
            tickers = [tickers]
        tickers = [t.upper().strip() for t in tickers]

        # Materialize NOW — we overwrite this same S3 path below; a lazy
        # read here would be destroyed by our own write.
        try:
            manifest_pd = self.load_inventory().toPandas()
        except ManifestMissing:  # <- was: except AttributeError:
            self.logger.warning("Manifest missing -> full rebuild instead.")
            return self.reconcile_inventory()

        membership = self._load_membership().filter(col("symbol").isin(tickers))
        if membership.count() == 0:
            self.logger.warning(f"No membership rows for tickers: {tickers}")
            return

        fresh_rows = self._derive(membership, self._load_bars(tickers=tickers))

        # Splice: drop the old rows for these tickers, union the fresh ones.
        kept = (self.spark.createDataFrame(manifest_pd)
                .filter(~col("symbol").isin(tickers)))
        full_manifest = kept.unionByName(fresh_rows, allowMissingColumns=True)

        full_manifest = full_manifest.cache()
        self.save_inventory(full_manifest)
        self._log_status_counts(full_manifest)
        return full_manifest

    # ------------------------------------------------------------------ #
    # Persistence + reporting                                            #
    # ------------------------------------------------------------------ #

    def save_inventory(self, df):
        """Machine-readable parquet to S3, human-readable JSON locally."""
        self.logger.info(f"Saving Yearly Manifest to S3: {self.manifest_path}...")
        df.write.mode("overwrite").parquet(self.manifest_path)

        try:
            output_dir = "metadata_reports_year"
            os.makedirs(output_dir, exist_ok=True)
            full_local_path = os.path.join(
                output_dir, f"inventory_{self.env_suffix}.json")

            pdf = df.orderBy(["header_year", "symbol"]).toPandas()
            data = pdf.to_dict(orient="records")

            with open(full_local_path, "w") as f:
                json.dump(data, f, indent=4, default=str)  # default=str handles all dates/timestamps

            self.logger.info(f"Local report saved to: {full_local_path}")
        except Exception as e:
            self.logger.warning(f"Could not save local JSON report: {e}")

    def load_inventory(self):
        """FAST MODE: read existing manifest from S3."""
        self.logger.info(f"Loading Yearly Inventory from {self.manifest_path}...")
        try:
            return self.spark.read.parquet(self.manifest_path)
        except Exception as e:
            self.logger.warning(f"Yearly inventory load failed ({e}).")
            raise ManifestMissing("Yearly manifest not found or unreadable.")  # <- was: raise AttributeError(...)


    def _log_status_counts(self, df):
            status_counts = {row["status"]: row["count"]
                             for row in df.groupBy("status").count().collect()}
            total = sum(status_counts.values())

            report_order = ["SYNCED", "PARTIAL_TAIL", "PARTIAL_HEAD", "NEEDS_DATA"]

            self.logger.info(f"Yearly status breakdown ({total} symbol-years):")
            for status in report_order:
                self.logger.info(f"  {status:<14} {status_counts.get(status, 0):>6} / {total}")
            for status in status_counts:
                if status not in report_order:
                    self.logger.warning(f"  UNEXPECTED STATUS {status}: {status_counts[status]}")
    def actionable_rows(self, yearly=None):
        """Yearly rows that genuinely need fetching: non-SYNCED minus excusals.
        THE single definition of 'actionable'. Both the top-level gap
        detection and the dispatcher's fetch list MUST come through here
        if they diverge, excused rows get re-fetched forever.
        """
        if yearly is None:
            yearly = self.load_inventory()

        year_bounds = (yearly.groupBy("symbol")
                        .agg(spark_min("header_year").alias("first_year"),
                            spark_max("header_year").alias("last_year")))


        return (yearly
                .join(year_bounds, on="symbol")
                .filter(col("status") != "SYNCED")
                # IPO rule: head gap on first year excused
                .filter(~((col("status") == "PARTIAL_HEAD") &
                            (col("header_year") == col("first_year"))))
                # tail rule: tail gap on last year excused
                # (current member -> staleness/updater; former -> delisted)
                .filter(~((col("status") == "PARTIAL_TAIL") &
                            (col("header_year") == col("last_year"))))
                # July-rollover guard: a window only a few days old may legitimately have
                # zero bars (July 1 on a weekend). Nothing is actionable until the window
                # is older than the same 7-day grace _derive uses on the edges.
                .filter(date_add(col("period_start"), 7) < col("period_end")))


