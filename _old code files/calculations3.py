import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pandas_ta as ta
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.functions import col
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType,
    DoubleType, IntegerType, BooleanType
)

from s3_store import S3ParquetStore
from strategies2 import StrategyB

# =====================================================================
# LOGGING FOR TA + TRADES
# =====================================================================

LOG_PATH_TA_TRADES = os.path.join("logs", "ta_trades.log")


def log_tt(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [TA/Trades] {msg}"
    print(line)
    try:
        os.makedirs("logs", exist_ok=True)
        with open(LOG_PATH_TA_TRADES, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


# =====================================================================
# MARKET STATS MANAGER (NEW)
# =====================================================================
class MarketStatsManager:
    """
    Calculates cross-sectional statistics (Market Median, Market StdDev)
    for the entire universe of stocks per day.
    """

    def __init__(self, spark):
        self.spark = spark

    def update_stats(self):
        log_tt("[MarketStats] Starting Market-Wide Stats Calculation...")
        start_t = time.time()
        store = S3ParquetStore(self.spark)

        # We derive the market_stats path from the TA path
        # e.g., .../ta_signals -> .../market_stats
        stats_path = store.ta_signals.replace("ta_signals", "market_stats")

        try:
            # 1. Read ALL TA data (Just the columns we need)
            # This allows us to see the "Whole Market" for every single day.
            df = self.spark.read.parquet(store.ta_signals) \
                .select("timestamp", "vol_yearly_median")

            # 2. Aggregation: Calculate Median and StdDev per Timestamp
            stats_df = df.groupBy("timestamp").agg(
                F.expr("percentile_approx(vol_yearly_median, 0.5)").alias("mkt_median_vol"),
                F.stddev("vol_yearly_median").alias("mkt_std_vol")
            )

            # 3. Write results
            stats_df.write.mode("overwrite").parquet(stats_path)

            log_tt(f"[MarketStats] Stats calculated & saved in {time.time() - start_t:.1f}s.")

        except Exception as e:
            log_tt(f"[MarketStats] CRITICAL ERROR: {e}")


# =====================================================================
# TRADES STORE MANAGER (UPDATED)
# =====================================================================

class TradesStoreManager:
    def __init__(self, spark):
        self.spark = spark
        # CRITICAL: This allows us to overwrite just one symbol's data
        self.spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    def ensure_trades_up_to_date(self):
        spark = self.spark
        store = S3ParquetStore(spark)

        log_tt("[Trades] Starting ensure_trades_up_to_date (Optimized by Symbol)...")

        # 1. DISCOVERY
        try:
            # We list symbols from the HISTORIC data first
            symbols_row = spark.read.parquet(store.historic) \
                .select("symbol").distinct().collect()

            all_symbols = sorted([r["symbol"] for r in symbols_row])
            log_tt(f"[Trades] Found {len(all_symbols)} symbols to process.")
        except Exception as e:
            log_tt(f"[Trades] CRITICAL ERROR reading symbol list: {e}")
            return

        # 2. PROCESS
        for sym in all_symbols:
            self.ensure_trades_for_symbol(sym)

        log_tt("[Trades] Update Complete.")

    def ensure_trades_for_symbol(self, symbol: str):
        start_t = time.time()
        spark = self.spark
        store = S3ParquetStore(spark)

        # Define path for Market Stats
        stats_path = store.ta_signals.replace("ta_signals", "market_stats")

        # --- DEBUG CHECK 1: Read Historic ---
        try:
            hist_df = spark.read.parquet(store.historic).filter(col("symbol") == symbol)
            if hist_df.rdd.isEmpty():
                log_tt(f"[Trades] Skipping {symbol}: Historic data found but EMPTY.")
                return
        except Exception as e:
            log_tt(f"[Trades] Skipping {symbol}: Could not read HISTORIC data. Error: {e}")
            return

        # --- DEBUG CHECK 2: Read TA Signals ---
        try:
            ta_df = spark.read.parquet(store.ta_signals).filter(col("symbol") == symbol)
            if ta_df.rdd.isEmpty():
                log_tt(f"[Trades] Skipping {symbol}: TA data exists but is EMPTY.")
                return
        except Exception as e:
            log_tt(f"[Trades] Skipping {symbol}: Could not read TA data path. Error: {e}")
            return

        # --- DEBUG CHECK 3: Join ---
        base_df = hist_df.alias("h").join(
            ta_df.alias("t"),
            on=["symbol", "timestamp", "year"],
            how="inner"
        )

        # --- NEW STEP: Join Market Stats & Calculate Z-Score ---
        try:
            mkt_df = spark.read.parquet(stats_path)

            # Join Daily Stats to the symbol data
            base_df = base_df.join(mkt_df, on="timestamp", how="left")

            # CALCULATE Z-SCORE: (MyVol - MarketMedian) / MarketStdDev
            base_df = base_df.withColumn(
                "vol_z_score",
                (F.col("vol_yearly_median") - F.col("mkt_median_vol")) / F.col("mkt_std_vol")
            )
            # Handle cases where std_vol might be 0 or null (fill with 0 z-score)
            base_df = base_df.fillna(0.0, subset=["vol_z_score"])

        except Exception as e:
            log_tt(f"[Trades] Warning: Could not load Market Stats ({e}). Z-Score will be 0.")
            base_df = base_df.withColumn("vol_z_score", F.lit(0.0))

        # Check if the join actually produced rows
        if base_df.rdd.isEmpty():
            log_tt(f"[Trades] Skipping {symbol}: Join result is EMPTY (Timestamps mismatch?).")
            return

        # STRATEGY
        try:
            strat_b = StrategyB(adx_min=20.0)
            trades_sdf = strat_b.build_trades(base_df)
        except Exception as e:
            log_tt(f"[Trades] Skipping {symbol}: Strategy crash. Error: {e}")
            return

        # WRITE
        try:
            (trades_sdf
             .withColumn("strategy", F.lit("b"))
             .withColumn("year", F.year("entry_date"))
             .write
             .partitionBy("symbol", "year")
             .mode("overwrite")
             .parquet(store.trades)
             )
        except Exception as e:
            log_tt(f"[Trades] Skipping {symbol}: Write failed. Error: {e}")
            return

        log_tt(f"[Trades] {symbol}: Updated in {time.time() - start_t:.1f}s.")


# =====================================================================
# TA STORE MANAGER
# =====================================================================

class TAStore_Manager:
    def __init__(self, spark):
        self.spark = spark
        # CRITICAL: Ensures we only overwrite the partitions we touch
        self.spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    def ensure_ta_up_to_date(self):
        """
        Optimized Driver:
        1. Lists SYMBOLS (Fast metadata read).
        2. Updates TA for each symbol individually.
        """
        spark = self.spark
        store = S3ParquetStore(spark)

        log_tt("[TA] Starting ensure_ta_up_to_date (Optimized by Symbol)...")

        # 1. DISCOVERY (Fast)
        try:
            symbols_row = spark.read.parquet(store.historic) \
                .select("symbol").distinct().collect()
            all_symbols = sorted([r["symbol"] for r in symbols_row])
            log_tt(f"[TA] Found {len(all_symbols)} symbols to process.")
        except Exception as e:
            log_tt(f"[TA] Error reading historic symbols: {e}")
            return

        # 2. PROCESS (Loop)
        for sym in all_symbols:
            self.ensure_ta_for_symbol(sym)

        log_tt("[TA] Update Complete.")

    def ensure_ta_for_symbol(self, symbol: str):
        start_t = time.time()
        spark = self.spark
        store = S3ParquetStore(spark)

        # 1. LOAD FULL HISTORY
        core_df = spark.read.parquet(store.historic).filter(col("symbol") == symbol)

        if core_df.rdd.isEmpty():
            log_tt(f"[TA] No historic data for {symbol}")
            return

        # 2. CALCULATE TA
        # FIXED: Removed 'self.spark' dependency in calculate_ta
        ta_calc = calculate_ta(core_df, "base", 20.0, 21, 1.0)
        df_with_ta = ta_calc.generate_strategy_signals_spark(core_df)

        # 3. CLEANUP
        df_ta_final = df_with_ta.drop("open", "high", "low", "close", "volume")

        # 4. WRITE (Dynamic Partitioning)
        (df_ta_final
         .write
         .partitionBy("symbol", "year")
         .mode("overwrite")
         .parquet(store.ta_signals)
         )

        log_tt(f"[TA] {symbol}: Calculated & Written in {time.time() - start_t:.1f}s")


# =====================================================================
# TECHNICAL INDICATOR CLASS (ROBUST / ERROR PROOF)
# =====================================================================

class calculate_ta:
    def __init__(self, spark_df, strategy="base", adx_min=20.0, bb_length=21, bb_std=1.0):
        # We do NOT store self.spark here to avoid PySparkRuntimeError
        self.strategy = strategy
        self.adx_min = adx_min
        self.bb_length = bb_length
        self.bb_std = bb_std

    def generate_strategy_signals_spark(self, sdf):
        schema = (
            "symbol string, timestamp timestamp, year int, "
            "open double, high double, low double, close double, volume double, "
            "tenkan_sen double, kijun_sen double, senkou_span_a double, senkou_span_b double, chikou_span double, "
            "bb_middle double, bb_lower double, bb_upper double, "
            "H_Volatility30 double, vol_yearly_median double, vol_quarterly_median double, "
            "MACD double, signal double, adx double"
        )

        def _calculate_all_pandas_ta(pdf):
            try:
                pdf = pdf.sort_values("timestamp")

                # --- 1. ICHIMOKU ---
                ichi_df, _ = pdf.ta.ichimoku(tenkan=9, kijun=26, senkou=52, lookahead=False)

                # Robust Safe Mapping
                pdf["tenkan_sen"] = ichi_df["ITS_9"]
                pdf["kijun_sen"] = ichi_df["IKS_26"]
                pdf["senkou_span_a"] = ichi_df["ISA_9"]
                pdf["senkou_span_b"] = ichi_df["ISB_26"]
                pdf["chikou_span"] = pdf["close"]

                # --- 2. BOLLINGER BANDS ---
                bb = pdf.ta.bbands(length=self.bb_length, std=self.bb_std)

                # Robust Column Finding
                bbl_col = next((c for c in bb.columns if c.startswith("BBL")), None)
                bbm_col = next((c for c in bb.columns if c.startswith("BBM")), None)
                bbu_col = next((c for c in bb.columns if c.startswith("BBU")), None)

                if not bbl_col: raise KeyError("Could not find Bollinger Band columns (BBL_*)")

                pdf["bb_lower"] = bb[bbl_col]
                pdf["bb_middle"] = bb[bbm_col]
                pdf["bb_upper"] = bb[bbu_col]

                # --- 3. MACD ---
                macd = pdf.ta.macd(fast=12, slow=26, signal=9)
                pdf["MACD"] = macd["MACD_12_26_9"]
                pdf["signal"] = macd["MACDs_12_26_9"]

                # --- 4. ADX ---
                adx = pdf.ta.adx(length=14)
                pdf["adx"] = adx["ADX_14"]

                # --- 5. VOLATILITY ---
                pdf["log_ret"] = pdf.ta.log_return()
                pdf["H_Volatility30"] = pdf["log_ret"].rolling(30).std() * (252 ** 0.5)

                pdf["vol_yearly_median"] = pdf["H_Volatility30"].rolling(window=252).median()
                pdf["vol_quarterly_median"] = pdf["H_Volatility30"].rolling(window=63).median()

                # --- 6. CLEANUP & FILL ---
                cols_to_fill = [
                    "tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b", "chikou_span",
                    "bb_lower", "bb_middle", "bb_upper",
                    "MACD", "signal", "adx",
                    "H_Volatility30", "vol_yearly_median", "vol_quarterly_median"
                ]

                for c in cols_to_fill:
                    if c in pdf.columns:
                        pdf[c] = pdf[c].fillna(0.0)

                return pdf[[
                    "symbol", "timestamp", "year",
                    "open", "high", "low", "close", "volume",
                    "tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b", "chikou_span",
                    "bb_middle", "bb_lower", "bb_upper",
                    "H_Volatility30", "vol_yearly_median", "vol_quarterly_median",
                    "MACD", "signal", "adx"
                ]]
            except Exception as e:
                print(f"!!! PANDAS ERROR on {pdf['symbol'].iloc[0]}: {e}")
                raise e

        return sdf.groupBy("symbol").applyInPandas(_calculate_all_pandas_ta, schema=schema)

