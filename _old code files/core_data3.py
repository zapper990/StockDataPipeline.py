import os
import time
import pandas as pd
from datetime import datetime, date, timedelta
from pyspark.sql import functions as F
from pyspark.sql.functions import col

from download_alpaca import download_alpaca
from s3_store import S3ParquetStore

LOG_PATH = os.path.join("logs", "build_core.log")


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    try:
        os.makedirs("logs", exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


class build_core_data:
    """
    Build and maintain core Russell data in S3.

    MODES:
    1. build_core(): Full historical backfill based on Excel headers.
    2. update_data(): Smart incremental update.
       Only updates stocks that are in the CURRENT Russell list
       OR have an active open trade.
    """

    def __init__(self, spark, file_name: str = "Test Russel List.xlsx"):
        self.spark = spark
        self.file_name = file_name
        self.downloader = download_alpaca()

    # ======================================================================
    # 1. ORCHESTRATOR (Full Build)
    # ======================================================================
    def build_core(self):
        store = S3ParquetStore(self.spark)
        core_path = store.historic or store.temp_master

        russell_lists = self.load_ticker_lists_with_title()
        if not russell_lists:
            raise RuntimeError("No Russell columns found in Excel file.")

        total_years = len(russell_lists)

        # Ensure each Russell year is built
        for idx, row in enumerate(russell_lists):
            header = row[0]  # e.g. "2019-2020"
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
        1. In the CURRENT Russell Year (last column of Excel).
        2. OR currently have an OPEN trade (is_open=True).
        """
        store = S3ParquetStore(spark)
        downloader = self.downloader
        core_path = store.historic or store.temp_master

        log(f"[Update] Starting Smart Update (Current Russell + Open Trades)...")

        # --- STEP 1: Get 'Current' Russell Tickers ---
        all_lists = self.load_ticker_lists_with_title()
        if not all_lists:
            log("[Update] Error: No Russell lists found in Excel.")
            return

        # Assume the LAST column in Excel is the "Current" year
        current_russell_header = all_lists[-1][0]
        # Clean tickers (ensure strings)
        current_russell_tickers = set([str(t) for t in all_lists[-1][1:]])

        log(f"[Update] Current Russell Year defined as: {current_russell_header} ({len(current_russell_tickers)} tickers)")

        # --- STEP 2: Get Tickers with Open Trades ---
        open_trade_tickers = set()
        try:
            # Check if trades table exists
            trades_df = spark.read.parquet(store.trades)
            # Filter for Open Trades
            open_rows = trades_df.filter("is_open = true").select("symbol").distinct().collect()
            open_trade_tickers = set([row["symbol"] for row in open_rows])

            if open_trade_tickers:
                log(f"[Update] Found {len(open_trade_tickers)} symbols with OPEN trades: {open_trade_tickers}")
            else:
                log("[Update] No open trades found.")

        except Exception:
            # This is normal on first run (no trades table yet)
            log("[Update] No existing trades table found. Ignoring open trades criteria.")

        # --- STEP 3: Create the Master "Watch List" ---
        watch_list = current_russell_tickers.union(open_trade_tickers)
        log(f"[Update] Total unique symbols to monitor: {len(watch_list)}")

        # --- STEP 4: Scan S3 for Status ---
        try:
            status_df = spark.read.parquet(core_path) \
                .groupBy("symbol") \
                .agg(F.max("timestamp").alias("max_ts")) \
                .collect()
        except Exception as e:
            log(f"[Update] Error reading existing core data: {e}")
            return

        if not status_df:
            log("[Update] No existing data found. Cannot run update.")
            return

        # --- STEP 5: Filter Candidates ---
        today = date.today()
        targets = []

        for row in status_df:
            sym = row["symbol"]
            max_ts = row["max_ts"]

            # CRITICAL FILTER: Must be in Watch List
            if sym not in watch_list:
                # We silently skip old symbols that were dropped from the index
                continue

            if not max_ts: continue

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
        # Find the oldest date among our TARGETS (ignore the dropped stocks)
        target_dates = [row["max_ts"].date() for row in status_df if row["symbol"] in targets]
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
            # For the current year, we only care if the START exists,
            # because the end year (e.g., 2025) might not be finished yet.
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

