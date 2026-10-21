import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pandas_ta as ta
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit, max as spark_max
from pyspark.sql.types import TimestampType

from s3_store import S3ParquetStore
# FIX: Import from the new strategy file
from strategies2 import StrategyB, StrategyB_Pyramid, StrategyB_first_20days

from functools import partial
import logging

# =====================================================================
# LOGGING FOR TA + TRADES
# =====================================================================

_logger = logging.getLogger("TA/Trades")

def log_tt(msg: str) -> None:
    _logger.info(msg)


# =====================================================================
# MARKET STATS MANAGER
# =====================================================================
class MarketStatsManager:
    """
    Calculates cross-sectional statistics (Market Median, Market StdDev)
    for the entire universe of stocks per day.

    OPTIMIZED: Uses Metadata Inventory for instant resume detection,
    with a full S3 scan preserved as a fail-safe.
    """

    def __init__(self, spark):
        self.spark = spark

    def update_stats(self, metadata_manager):
        log_tt("[MarketStats] Starting Market-Wide Stats Calculation...")
        start_t = time.time()
        store = metadata_manager.store        # was: S3ParquetStore(self.spark)
        stats_path = store.ta_signals.replace("ta_signals", "market_stats")

        try:
            # 1. DETERMINE RESUME POINT (Fast Path with S3 Fail-safe)
            last_processed_date = None
            write_mode = "overwrite"

            # Attempt Fast Path via Metadata
            try:
                # We check the manifest to see if we've successfully processed this environment before
                inventory_df = metadata_manager.load_inventory()

                # Check S3 for existing stats to see if we can perform an INCREMENTAL append
                # This is the most reliable way to check the actual state of the stats file
                existing_stats = self.spark.read.parquet(stats_path)
                last_row = existing_stats.agg(F.max("timestamp").alias("max_ts")).collect()

                if last_row and last_row[0]["max_ts"]:
                    last_processed_date = last_row[0]["max_ts"]
                    write_mode = "append"
                    log_tt(f"[MarketStats] Fast Path: Resuming from {last_processed_date} (Incremental).")
                else:
                    log_tt("[MarketStats] Fast Path: No existing stats found. Full Update initiated.")

            except Exception as e:
                # FAIL-SAFE: If metadata or existing parquet read fails, we revert to a fresh scan
                log_tt(f"[MarketStats] Fast Path unavailable ({e}). Reverting to S3 check...")
                try:
                    # Manual check of the stats directory
                    existing_stats = self.spark.read.parquet(stats_path)
                    last_row = existing_stats.agg(F.max("timestamp").alias("max_ts")).collect()
                    if last_row and last_row[0]["max_ts"]:
                        last_processed_date = last_row[0]["max_ts"]
                        write_mode = "append"
                except:
                    log_tt("[MarketStats] Fail-safe: No valid stats found on S3. Mode: OVERWRITE.")

            # 2. READ TA DATA (Targeted Load)
            # We select only the timestamp and the volatility metric to minimize RAM usage
            df = self.spark.read.parquet(store.ta_signals) \
                .select("timestamp", "vol_yearly_median")

            # Apply the incremental filter if we found a resume point
            if last_processed_date:
                df = df.filter(col("timestamp") > last_processed_date)

            # 3. SHORT-CIRCUIT CHECK
            # We check if there's actually any new data before spinning up the executors
            if df.limit(1).count() == 0:
                log_tt("[MarketStats] Market stats are already up to date. Skipping.")
                return

            # 4. AGGREGATION: Calculate Cross-Sectional Stats
            # percentile_approx(0.5) gives us the median across all stocks for each day
            log_tt(f"[MarketStats] Processing new data (Mode: {write_mode})...")
            stats_df = df.groupBy("timestamp").agg(
                F.expr("percentile_approx(vol_yearly_median, 0.5)").alias("mkt_median_vol"),
                F.stddev("vol_yearly_median").alias("mkt_std_vol")
            )

            # 5. WRITE TO S3
            # 'append' adds new daily rows to the existing parquet structure
            stats_df.write.mode(write_mode).parquet(stats_path)

            duration = time.time() - start_t
            log_tt(f"[MarketStats] Update finished in {duration:.1f}s.")

        except Exception as e:
            log_tt(f"[MarketStats] CRITICAL ERROR: {e}")


# =====================================================================
# TRADES STORE MANAGER
# =====================================================================

class TradesStoreManager:
    def __init__(self, spark, metadata_manager, batch_size=250, strategy_name="StrategyB_first_20days"):
        self.spark = spark
        self.metadata_manager = metadata_manager
        self.store = metadata_manager.store  # ONE dataset identity, inherited
        self.batch_size = batch_size
        self.strategy_name = strategy_name
        self.spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

        # Decide which schema to use based on strategy_name
        if self.strategy_name == "StrategyB":
            self.trades_schema = StrategyB.TRADE_SCHEMA_BASE
        elif self.strategy_name == "StrategyB_PYRAMID":
            self.trades_schema = StrategyB_Pyramid.TRADE_SCHEMA_PYRAMID
        elif self.strategy_name == "StrategyB_first_20days":
            self.trades_schema = StrategyB_first_20days.TRADE_SCHEMA_FIRST_20DAYS
        else:
            raise ValueError(f"Unknown strategy_name='{self.strategy_name}'. "
                             f"Use 'StrategyB' or 'StrategyB_PYRAMID' or 'StrategyB_first_20days'.")


    def ensure_trades_up_to_date(self, metadata_manager):
        """
        v5 behavior:
          - Uses metadata inventory for fast symbol list (falls back to S3 scan)
          - Restores 'close' by joining TA with historic prices
          - Joins market_stats on timestamp and derives market_z

        v4 writer behavior:
          - Writes via store.write_trades_for_year(trades_df, year=Y)
          - Partitioning on S3 is: symbol / year / strategy
        """
        log_tt("[Trades] Starting Metadata-Optimized trade generation (v5 metadata + v4 S3 writer).")
        start_total = time.time()

        store = self.store

        # ------------------------------------------------------------------
        # 1) FAST PATH: symbols from metadata inventory (fallback to S3 scan)
        # ------------------------------------------------------------------
        try:
            inventory_df = metadata_manager.load_inventory()
            ready_symbols_df = inventory_df.filter(F.col("last_ta_ts").isNotNull())
            symbols = [r["symbol"] for r in ready_symbols_df.select("symbol").collect()]

            if not symbols:
                log_tt("[Trades] No symbols marked as TA-ready in metadata inventory. Skipping.")
                return

            log_tt(f"[Trades] Fast Path successful. Found {len(symbols)} symbols to process.")
        except Exception as e:
            log_tt(f"[Trades] Metadata Fast Path failed: {e}. Falling back to manual S3 scan.")
            temp_ta_df = self.spark.read.parquet(store.ta_signals)
            symbols = [row.symbol for row in temp_ta_df.select("symbol").distinct().collect()]

        # ------------------------------------------------------------------
        # 2) DATA PREP: restore close + join market stats + derive market_z
        # ------------------------------------------------------------------
        ta_df = self.spark.read.parquet(store.ta_signals)
        price_df = self.spark.read.parquet(store.historic).select("symbol", "timestamp", "open", "high", "low", "close")
        stats_path = store.ta_signals.replace("ta_signals", "market_stats")

        try:
            mkt_df = self.spark.read.parquet(stats_path)

            # RESTORE close (TA stage dropped it) + attach market stats
            ta_with_prices = ta_df.join(price_df, on=["symbol", "timestamp"], how="inner")
            joined_df = ta_with_prices.join(mkt_df, on="timestamp", how="left")

            # Align column names StrategyB expects
            joined_df = (
                joined_df
                .withColumnRenamed("mkt_median_vol", "mkt_center")
                .withColumnRenamed("mkt_std_vol", "mkt_scale")
            )

            joined_df = (
                joined_df
                .withColumn(
                    "market_z",
                    (F.col("vol_yearly_median") - F.col("mkt_center")) / F.col("mkt_scale")
                )
                .fillna(0.0, subset=["market_z", "mkt_center", "mkt_scale"])
            )

        except Exception as e:
            log_tt(f"[Trades] Market Stats Join or Load Failed: {e}")
            return

        # ------------------------------------------------------------------
        # 3) PARALLEL BATCHING (symbols are already known from metadata)
        # ------------------------------------------------------------------
        batches = [symbols[i:i + self.batch_size] for i in range(0, len(symbols), self.batch_size)]
        log_tt(f"[Trades] Distributing {len(symbols)} symbols into {len(batches)} parallel batches.")

        for i, batch in enumerate(batches):
            batch_start = time.time()
            log_tt(f"[Trades] Starting Batch {i + 1}/{len(batches)} (Parallel)...")

            batch_df = joined_df.filter(F.col("symbol").isin(batch))

            # Critical for StrategyB’s shift-based logic
            ordered_batch_df = batch_df.sortWithinPartitions("symbol", "timestamp")

            worker_fn = partial(
                TradesStoreManager._calculate_trades_parallel_static,
                strategy_name=self.strategy_name,
                trades_schema=self.trades_schema
            )

            trades_df = ordered_batch_df.groupBy("symbol").applyInPandas(
                worker_fn,
                schema=self.trades_schema
            )

            # Ensure required columns exist for the S3 partition scheme
            if "strategy" not in trades_df.columns:
                trades_df = trades_df.withColumn("strategy", F.lit(self.strategy_name))

            # Add year once (from entry_date)
            # (Writer can derive year too, but doing it here avoids repeating the work)
            if "year" not in trades_df.columns:
                trades_df = trades_df.withColumn(
                    "year",
                    F.year(F.col("entry_date").cast("timestamp"))
                )

            # ------------------------------------------------------------------
            # 4) WRITE via canonical store writer (batch by batch overwrite)
            # ------------------------------------------------------------------
            store.write_trades_batch(trades_df)

            log_tt(f"[Trades] Batch {i + 1} Finished in {time.time() - batch_start:.1f}s.")

        log_tt(f"[Trades] Full Production Rip Complete in {time.time() - start_total:.1f}s.")

    @staticmethod
    def _calculate_trades_parallel_static(
            pdf: pd.DataFrame,
            strategy_name: str,
            trades_schema
    ) -> pd.DataFrame:
        """
        Runs inside Pandas worker (one symbol at a time).

        DO NOT capture `self` here. Keep it deterministic & pickle-safe.
        Must return columns matching trades_schema.
        """
        schema_cols = [f.name for f in trades_schema.fields]

        if pdf.empty:
            return pd.DataFrame(columns=schema_cols)

        # Pick strategy
        if strategy_name == "StrategyB":
            out = StrategyB().pair_enter_exit(pdf)
            if "strategy" not in out.columns:
                out["strategy"] = "StrategyB"

        elif strategy_name == "StrategyB_PYRAMID":
            out = StrategyB_Pyramid().pair_enter_exit(pdf)
            if "strategy" not in out.columns:
                out["strategy"] = "StrategyB_PYRAMID"

        elif strategy_name == "StrategyB_first_20days":
            out = StrategyB_first_20days().pair_enter_exit(pdf)
            if "strategy" not in out.columns:
                out["strategy"] = "StrategyB_first_20days"

        else:
            # Should never hit due to __init__ validation
            return pd.DataFrame(columns=schema_cols)

        # Conform to schema: add missing cols as nulls and order them
        for c in schema_cols:
            if c not in out.columns:
                out[c] = None
        out = out[schema_cols]

        return out


# =====================================================================
# TA STORE MANAGER (OPTIMIZED)
# =====================================================================

class TAStore_Manager:
    # 1. Update __init__ to accept batch_size as a parameter
    def __init__(self, spark, metadata_manager, batch_size=250):   # drop the =None
        self.spark = spark
        self.metadata_manager = metadata_manager
        self.store = metadata_manager.store   # ← the missing line
        self.batch_size = batch_size
        self.spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
        self.WARMUP_DAYS = 430

    def get_existing_ta_status(self, store):
        """
        OPTIMIZED: Uses MetadataManager to get {symbol: last_date} map instantly.
        """
        # A. FAST PATH (Use Metadata Manager)
        if self.metadata_manager:
            log_tt("[TA] Loading TA status from Fast Metadata Inventory...")
            try:
                inventory_df = self.metadata_manager.load_inventory()
                active_df = inventory_df.filter(
                    col("last_ta_ts").isNotNull()
                ).select("symbol", col("last_ta_ts").alias("last_processed_date"))

                rows = active_df.collect()
                status_map = {row['symbol']: row['last_processed_date'] for row in rows}

                log_tt(f"[TA] Fast Load Success. Found {len(status_map)} symbols in cache.")
                return status_map

            except Exception as e:
                log_tt(f"[TA] Fast load failed or inventory empty ({e}). Falling back to SLOW SCAN.")

        # B. SLOW PATH (Fallback - Scans S3)
        try:
            log_tt("[TA] Scanning S3 TA directory (Slow)...")
            df = self.spark.read.parquet(store.ta_signals)
            status_df = df.groupBy("symbol").agg(spark_max("timestamp").alias("last_ts"))
            rows = status_df.collect()
            status_map = {row['symbol']: row['last_ts'] for row in rows}
            return status_map
        except Exception:
            log_tt("[TA] No existing TA data found. Running FULL initialization.")
            return {}

    def ensure_ta_up_to_date(self):
        spark = self.spark
        store = self.store

        # 2. Use self.batch_size instead of a hardcoded 50
        log_tt(f"[TA] Starting ensure_ta_up_to_date (Batch Size: {self.batch_size})...")

        try:
            symbols_row = spark.read.parquet(store.historic).select("symbol").distinct().collect()
            all_symbols = sorted([r["symbol"] for r in symbols_row])
            existing_status = self.get_existing_ta_status(store)
            log_tt(f"[TA] Found {len(all_symbols)} historic symbols.")
        except Exception as e:
            log_tt(f"[TA] Error reading historic symbols: {e}")
            return

        # 3. Reference self.batch_size in the chunking logic
        batches = [all_symbols[i:i + self.batch_size] for i in range(0, len(all_symbols), self.batch_size)]
        total_batches = len(batches)

        log_tt(f"[TA] Processing {total_batches} batches...")

        for i, batch in enumerate(batches):
            log_tt(f"[TA] Starting Batch {i + 1}/{total_batches} ({len(batch)} symbols)...")
            self.process_batch(batch, existing_status)

        log_tt("[TA] Update Complete.")

    def process_batch(self, batch_symbols: list, existing_status: dict):
        start_t = time.time()
        spark = self.spark
        store = self.store

        # --- STEP 1: Determine Load Strategy (Incremental vs Full) ---
        # We need to find the "cut off" date for this batch.
        # To be safe, we take the MINIMUM last_date of the batch.
        # (If one symbol is new, we treat the whole batch as needing a deeper history load).

        batch_last_dates = [existing_status.get(s) for s in batch_symbols]

        if None in batch_last_dates:
            # If ANY symbol in this batch has never been processed, we assume FULL LOAD for safety.
            # (Or we could split the batch, but this is simpler).
            is_incremental = False
            fetch_start_date = None
            log_tt("   -> Mode: FULL HISTORY (New symbols detected in batch)")
        else:
            # All symbols exist. Find the oldest "last processed" date.
            min_last_ts = min(batch_last_dates)

            # Define Warmup Start: (Last Processed - Warmup Buffer)
            fetch_start_date = min_last_ts - timedelta(days=self.WARMUP_DAYS)
            is_incremental = True
            log_tt(f"   -> Mode: INCREMENTAL. Loading data since {fetch_start_date.date()} (Warmup)")

        # --- STEP 2: Read History ---
        try:
            hist_df = spark.read.parquet(store.historic).filter(col("symbol").isin(batch_symbols))

            if is_incremental and fetch_start_date:
                # Filter History to reduce RAM usage (Optimization)
                hist_df = hist_df.filter(col("timestamp") >= fetch_start_date)

            if hist_df.rdd.isEmpty():
                log_tt(f"[TA] Warning: Batch empty. Skipping.")
                return
        except Exception as e:
            log_tt(f"[TA] Error reading batch: {e}")
            return

        # --- STEP 3: Calculate TA ---
        ta_calc = calculate_ta(hist_df, "base", 20.0, 21, 1.0)
        df_with_ta = ta_calc.generate_strategy_signals_spark(hist_df)

        # --- STEP 4: Filter & Write ---
        # Drop raw columns to save space
        df_ta_final = df_with_ta.drop("open", "high", "low", "close", "volume")

        try:
            if is_incremental:
                # CRITICAL: We calculated TA on (Old + New) data.
                # We must now discard the "Old" data so we don't duplicate it or overwrite it incorrectly.

                # We need a DataFrame of {symbol, last_ts} to filter properly per symbol
                # Create a small DF from our status map
                status_rows = [(s, existing_status[s]) for s in batch_symbols if s in existing_status]
                cutoff_df = spark.createDataFrame(status_rows, ["symbol", "last_ts"])

                # Join and Filter: Keep only rows NEWER than what we already have
                df_ta_final = df_ta_final.join(cutoff_df, on="symbol", how="inner") \
                    .filter(col("timestamp") > col("last_ts")) \
                    .drop("last_ts")

                # Check if we have anything new to write
                if df_ta_final.rdd.isEmpty():
                    log_tt("   -> No new data to write for this batch.")
                    return

                # WRITE MODE: APPEND
                # We use append because we are adding distinct new timestamps.
                # If we used 'overwrite' with partitionBy('year'), it would delete the rest of 2025!
                (df_ta_final
                 .write
                 .partitionBy("symbol", "year")
                 .mode("append")
                 .parquet(store.ta_signals)
                 )

            else:
                # FULL LOAD MODE
                # Standard overwrite is safe here as we are rebuilding the symbols.
                (df_ta_final
                 .write
                 .partitionBy("symbol", "year")
                 .mode("overwrite")
                 .parquet(store.ta_signals)
                 )

            duration = time.time() - start_t
            log_tt(f"[TA] Batch Finished: {duration:.1f}s")

        except Exception as e:
            log_tt(f"[TA] Error writing batch: {e}")


# =====================================================================
# TECHNICAL INDICATOR CLASS (No Changes Needed Here)
# =====================================================================

class calculate_ta:
    def __init__(self, spark_df, strategy="base", adx_min=20.0, bb_length=21, bb_std=1.0):
        self.strategy = strategy
        self.adx_min = adx_min
        self.bb_length = bb_length
        self.bb_std = bb_std

    def generate_strategy_signals_spark(self, sdf):
        # UPDATED SCHEMA: Added self_center, self_scale
        schema = (
            "symbol string, timestamp timestamp, year int, "
            "open double, high double, low double, close double, volume double, "
            "tenkan_sen double, kijun_sen double, senkou_span_a double, senkou_span_b double, chikou_span double, "
            "bb_middle double, bb_lower double, bb_upper double, "
            "H_Volatility30 double, vol_yearly_median double, vol_quarterly_median double, "
            "MACD double, signal double, adx double, "
            "self_z double, self_center double, self_scale double, atr double"
        )

        def _calculate_all_pandas_ta(pdf):
            try:
                pdf = pdf.sort_values("timestamp")

                # ... (Standard Indicators: Ichimoku, BB, MACD, ADX, ATR remain same) ...
                ichi_df, _ = pdf.ta.ichimoku(tenkan=9, kijun=26, senkou=52, lookahead=False)
                pdf["tenkan_sen"] = ichi_df["ITS_9"]
                pdf["kijun_sen"] = ichi_df["IKS_26"]
                pdf["senkou_span_a"] = ichi_df["ISA_9"]
                pdf["senkou_span_b"] = ichi_df["ISB_26"]
                pdf["chikou_span"] = pdf["close"]

                bb = pdf.ta.bbands(length=self.bb_length, std=self.bb_std)
                pdf["bb_lower"] = bb[next(c for c in bb.columns if c.startswith("BBL"))]
                pdf["bb_middle"] = bb[next(c for c in bb.columns if c.startswith("BBM"))]
                pdf["bb_upper"] = bb[next(c for c in bb.columns if c.startswith("BBU"))]

                macd = pdf.ta.macd(fast=12, slow=26, signal=9)
                pdf["MACD"] = macd["MACD_12_26_9"]
                pdf["signal"] = macd["MACDs_12_26_9"]

                adx = pdf.ta.adx(length=14)
                pdf["adx"] = adx["ADX_14"]
                pdf["atr"] = pdf.ta.atr(length=14)

                # Volatility
                pdf["log_ret"] = pdf.ta.log_return()
                pdf["H_Volatility30"] = pdf["log_ret"].rolling(30).std() * (252 ** 0.5)
                pdf["vol_yearly_median"] = pdf["H_Volatility30"].rolling(window=252).median()
                pdf["vol_quarterly_median"] = pdf["H_Volatility30"].rolling(window=63).median()

                # === UPDATED: Self Z + Center + Scale ===
                # The "Center" is the 1-Year Mean of Volatility
                pdf["self_center"] = pdf["H_Volatility30"].rolling(window=252).mean()
                # The "Scale" is the 1-Year StdDev of Volatility
                pdf["self_scale"] = pdf["H_Volatility30"].rolling(window=252).std()

                pdf["self_z"] = (pdf["H_Volatility30"] - pdf["self_center"]) / pdf["self_scale"]

                # Cleanup
                cols_to_fill = [
                    "tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b", "chikou_span",
                    "bb_lower", "bb_middle", "bb_upper", "MACD", "signal", "adx",
                    "H_Volatility30", "vol_yearly_median", "vol_quarterly_median",
                    "self_z", "self_center", "self_scale", "atr"
                ]
                for c in cols_to_fill:
                    if c in pdf.columns:
                        pdf[c] = pdf[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)

                return pdf[[
                    "symbol", "timestamp", "year",
                    "open", "high", "low", "close", "volume",
                    "tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b", "chikou_span",
                    "bb_middle", "bb_lower", "bb_upper",
                    "H_Volatility30", "vol_yearly_median", "vol_quarterly_median",
                    "MACD", "signal", "adx",
                    "self_z", "self_center", "self_scale", "atr"
                ]]
            except Exception as e:
                print(f"!!! PANDAS ERROR on {pdf['symbol'].iloc[0]}: {e}")
                raise e

        return sdf.groupBy("symbol").applyInPandas(_calculate_all_pandas_ta, schema=schema)