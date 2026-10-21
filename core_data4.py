import os
import time
import pandas as pd
from datetime import datetime, date, timedelta
from pyspark.sql import functions as F
from pyspark.sql.functions import col

from download_alpaca import download_alpaca
from s3_store import S3ParquetStore
import logging

_logger = logging.getLogger("CoreBuild")

def log(msg: str):
    _logger.info(msg)


class build_core_data:
    """
    Build and maintain core Russell data in S3.
    OPTIMIZED: Uses MetadataManager for fast lookups in update_data().
    """

    def __init__(self, spark, store, metadata_manager=None, file_name: str = "Test Russel List.xlsx"):
        self.spark = spark
        self.store = store
        self.metadata_manager = metadata_manager  # <--- Store it
        self.file_name = file_name
        self.downloader = download_alpaca()

    # ======================================================================
    # 1. ORCHESTRATOR (Full Build)
    # ======================================================================
    def build_core(self):
        store = self.store
        core_path = store.historic or store.temp_master

        russell_lists = self.load_ticker_lists_with_title()
        if not russell_lists:
            raise RuntimeError("No Russell columns found in Excel file.")

        total_years = len(russell_lists)

        # Ensure each Russell year is built
        for idx, row in enumerate(russell_lists):
            header = row[0]
            tickers = row[1:]

            log(f"[build_core] ===== Russell {header} ({idx + 1}/{total_years}) | {len(tickers)} tickers =====")

            if not tickers:
                continue

            self.ensure_russell_year_built(
                store=store,
                core_path=core_path,
                header=header,
                tickers=tickers,
                is_last_russell_year=(idx == total_years - 1),
            )

        log("All Russell bulk years ensured. Running smart incremental catch-up...")
        self.update_data(self.spark)

    # ======================================================================
    # 2. SMART UPDATE (Current List + Open Trades)
    # ======================================================================
    def update_data(self, spark, lookback_limit_days=None):
        """
        Scans S3 and updates ONLY symbols that are:
        1. In the CURRENT Russell Year.
        2. OR currently have an OPEN trade.
        """
        store = self.store
        downloader = self.downloader
        core_path = store.historic or store.temp_master

        log(f"[Update] Starting Smart Update (Current Russell + Open Trades)...")

        # --- STEP 1: Get 'Current' Russell Tickers ---
        all_lists = self.load_ticker_lists_with_title()
        if not all_lists:
            log("[Update] Error: No Russell lists found in Excel.")
            return

        current_russell_header = all_lists[-1][0]
        current_russell_tickers = set([str(t) for t in all_lists[-1][1:]])

        log(f"[Update] Current Russell Year defined as: {current_russell_header} ({len(current_russell_tickers)} tickers)")

        # --- STEP 2: Get Tickers with Open Trades ---
        open_trade_tickers = set()
        try:
            trades_df = spark.read.parquet(store.trades)
            open_rows = trades_df.filter("is_open = true").select("symbol").distinct().collect()
            open_trade_tickers = set([row["symbol"] for row in open_rows])

            if open_trade_tickers:
                log(f"[Update] Found {len(open_trade_tickers)} symbols with OPEN trades.")
            else:
                log("[Update] No open trades found.")
        except Exception:
            log("[Update] No existing trades table found. Ignoring open trades criteria.")

        # --- STEP 3: Create the Master "Watch List" ---
        watch_list = current_russell_tickers.union(open_trade_tickers)
        log(f"[Update] Total unique symbols to monitor: {len(watch_list)}")

        # --- STEP 4: Determine Status (OPTIMIZED) ---
        status_map = {}

        # A. FAST PATH (Metadata)
        if self.metadata_manager:
            log("[Update] Checking status via Metadata Manager...")
            try:
                inv_df = self.metadata_manager.load_inventory()
                # We need {symbol: last_historic_ts}
                rows = inv_df.select("symbol", "last_historic_ts").collect()
                # Convert to dict, filtering out None timestamps
                status_map = {r["symbol"]: r["last_historic_ts"] for r in rows if r["last_historic_ts"]}
                log(f"[Update] Loaded status for {len(status_map)} symbols from Metadata.")
            except Exception as e:
                log(f"[Update] Metadata load failed ({e}). Falling back to Scan.")

        # B. SLOW PATH (Scan S3) - Only if metadata failed or missing
        if not status_map:
            try:
                log("[Update] Scanning full S3 historic data (Slow)...")
                status_df = spark.read.parquet(core_path) \
                    .groupBy("symbol") \
                    .agg(F.max("timestamp").alias("max_ts")) \
                    .collect()
                status_map = {r["symbol"]: r["max_ts"] for r in status_df}
            except Exception as e:
                log(f"[Update] Error reading existing core data: {e}")
                return

        # --- STEP 5: Filter Candidates ---
        today = date.today()
        targets = []

        for sym in watch_list:
            # If we have no history for this active symbol, we can't do an "update".
            # (It should have been caught by ensure_russell_year_built, or it's a new open trade symbol).
            if sym not in status_map:
                continue

            max_ts = status_map[sym]
            last_date = max_ts.date()

            # If already fresh (updated today or yesterday), skip
            if last_date >= (today - timedelta(days=1)):
                continue

            targets.append(sym)

        if not targets:
            log("[Update] All active symbols are up to date.")
            return

        log(f"[Update] Updating {len(targets)} active symbols...")

        # --- STEP 6: Define Batch Range ---
        # Find the oldest date among our TARGETS
        target_dates = [status_map[s].date() for s in targets]
        if not target_dates: return

        min_last_date = min(target_dates)
        start_date = min_last_date + timedelta(days=1)

        market_is_open = downloader.market_open()
        end_date = today - timedelta(days=1) if market_is_open else today

        if start_date > end_date:
            log(f"[Update] Start date {start_date} > End date {end_date}. Nothing to do.")
            return

        log(f"[Update] Downloading gap: {start_date} -> {end_date}")

        # --- STEP 7: Download & Append ---
        new_df = downloader.alpaca_group_download_spark(
            spark=spark,
            tickers=targets,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            batch_size=200,
            auto_adjust=True,
        )

        if new_df.rdd.isEmpty():
            log("[Update] Alpaca returned no data for this range.")
            return

        log(f"[Update] Appending {new_df.count()} new rows to S3...")

        (new_df
         .withColumn("year", F.year("timestamp"))
         .write
         .partitionBy("symbol", "year")
         .mode("append")
         .parquet(core_path)
         )

        log("[Update] Smart catch-up complete.")

    # ======================================================================
    # Helpers
    # ======================================================================
    def check_partition_exists(self, core_path: str, symbol: str, year: int) -> bool:
        try:
            count = self.spark.read.parquet(core_path) \
                .filter(col("symbol") == symbol) \
                .filter(col("year") == year) \
                .limit(1) \
                .count()
            return count > 0
        except Exception:
            return False

    def russell_year_has_data(self, core_path: str, header: str, tickers: list,
                              is_last_russell_year: bool = False) -> bool:
        y_start, y_end = self.parse_russell_header(header)
        canary_ticker = tickers[0]

        has_start_year = self.check_partition_exists(core_path, canary_ticker, y_start)
        has_end_year = self.check_partition_exists(core_path, canary_ticker, y_end)

        if is_last_russell_year:
            if has_start_year:
                log(f"[Russell {header}] (Canary: {canary_ticker}) LAST YEAR → {y_start} present → OK")
                return True
            else:
                return False

        if has_start_year and has_end_year:
            log(f"[Russell {header}] (Canary: {canary_ticker}) both {y_start}/{y_end} present → OK")
            return True

        return False

    def ensure_russell_year_built(self, store: S3ParquetStore, core_path: str, header: str, tickers: list[str],
                                  is_last_russell_year: bool = False):
        if self.russell_year_has_data(core_path, header, tickers, is_last_russell_year):
            log(f"[Bootstrap] Russell {header}: already present → skipping.")
            return

        start, end = self.header_to_date(header)
        if start is None or end is None: return

        log(f"[Bootstrap] Russell {header}: Downloading {start} to {end}...")

        sdf_year = self.downloader.alpaca_group_download_spark(
            spark=self.spark,
            tickers=tickers,
            start=start,
            end=end,
            batch_size=200,
            auto_adjust=True,
        )

        log(f"[Bootstrap] Russell {header}: Writing to S3...")

        (sdf_year
         .withColumn("year", F.year("timestamp"))
         .write
         .partitionBy("symbol", "year")
         .mode("append")
         .parquet(core_path)
         )

        log(f"[Bootstrap] Russell {header}: Done.")

    def load_ticker_lists_with_title(self):
        path = os.path.join("data", self.file_name)
        df = pd.read_excel(path)
        df.columns = df.columns.map(str)
        log(f"Loaded headers: {df.columns.tolist()}")
        time.sleep(2)
        out = []
        for col in df.columns:
            tickers = df[col].dropna().astype(str).tolist()
            out.append([col] + tickers)
        return out

    @staticmethod
    def parse_russell_header(header: str):
        parts = header.split("-")
        y_start = int(parts[0])
        y_end = int(parts[1])
        return y_start, y_end

    @staticmethod
    def header_to_date(item: str):
        start, end = item.split("-")
        start = start + "-07-01"
        end = end + "-06-30"
        start_date = datetime.strptime(start, "%Y-%m-%d").date()
        end_date = datetime.strptime(end, "%Y-%m-%d").date()
        today = date.today()
        if start_date >= today: return None, None
        if end_date >= today: end_date = today - timedelta(days=1)
        return start_date.isoformat(), end_date.isoformat()

