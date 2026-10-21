import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.functions import col
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType,
    DoubleType, IntegerType, BooleanType
)

from s3_store import S3ParquetStore
from strategies import StrategyB

# =====================================================================
# LOGGING FOR TA + TRADES
# =====================================================================

LOG_PATH_TA_TRADES = os.path.join("logs", "ta_trades.log")


def log_tt(msg: str) -> None:
    """
    Log TA/Trades messages to console AND logs/ta_trades.log
    with timestamps.
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [TA/Trades] {msg}"

    print(line)

    os.makedirs("logs", exist_ok=True)
    with open(LOG_PATH_TA_TRADES, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# =====================================================================
# TRADES STORE MANAGER
# =====================================================================

class TradesStoreManager:
    """
    Manages paired trades for STRATEGY B.
    """

    def __init__(self, spark):
        self.spark = spark

    # ------------------------------------------------------------------
    # High-level orchestrator (Smart Update)
    # ------------------------------------------------------------------
    def ensure_trades_up_to_date(self):
        spark = self.spark
        store = S3ParquetStore(spark)

        hist_path = store.historic
        trades_path = store.trades

        log_tt(f"[Trades] Starting ensure_trades_up_to_date()")
        log_tt(f"[Trades] Historic path: {hist_path}")
        log_tt(f"[Trades] Trades   path: {trades_path}")

        # Get distinct years that exist in historic
        try:
            h_df = spark.read.parquet(hist_path)
            hist_years = (
                h_df.select("year")
                .distinct()
                .rdd.map(lambda r: r["year"])
                .collect()
            )
            hist_years = sorted(list(set(hist_years)))
        except Exception as e:
            log_tt(f"[Trades] Could not read historic data at {hist_path}: {e}")
            return

        if not hist_years:
            log_tt("[Trades] No historic years found; nothing to do.")
            return

        latest_year = max(hist_years)
        log_tt(f"[Trades] Historic years detected: {hist_years} (Latest: {latest_year})")

        # Recompute trades...
        for year in hist_years:
            # 1. Check if we have input data
            has_hist_year = store.year_partition_has_data(hist_path, year)
            if not has_hist_year:
                log_tt(f"[Trades] Year {year} has no historic; skipping.")
                continue

            # 2. Check if we already have TRADES for this year
            has_trades_year = store.year_partition_has_data(trades_path, year)

            # 3. LOGIC: Skip if it's an old year AND we already have trades
            if year < latest_year and has_trades_year:
                log_tt(f"[Trades] Year {year} already has trades. Skipping (Historic).")
                continue

            # 4. If it's the LATEST year, or a missing old year, compute it.
            if year == latest_year:
                log_tt(f"[Trades] Year {year} is the LATEST year. Recomputing to include new signals...")
            else:
                log_tt(f"[Trades] Year {year} missing trades. Computing...")

            self.ensure_trades_for_year(year)

        log_tt(f"[Trades] ensure_trades_up_to_date() finished.")

    # ------------------------------------------------------------------
    # Per-year trades build (Strategy B, no warm-up year)
    # ------------------------------------------------------------------
    def ensure_trades_for_year(self, year: int):
        """
        Compute trades for calendar year Y using STRATEGY 'b', based on
        already-stored TA features for that year (no TA recompute here).
        """
        start_t = time.time()
        spark = self.spark
        store = S3ParquetStore(spark)

        hist_path = store.historic
        ta_path = store.ta_signals

        log_tt(f"[Trades] ----- Year {year}: begin Strategy B trades build -----")

        # 1) Load historic + TA only for year Y
        if not store.year_partition_has_data(hist_path, year):
            log_tt(f"[Trades] No historic data for year={year}; skipping.")
            return

        if not store.year_partition_has_data(ta_path, year):
            log_tt(f"[Trades] No TA data for year={year}; cannot build trades yet.")
            return

        log_tt(f"[Trades] Year {year}: reading historic partition...")
        hist_df = (
            spark.read.parquet(hist_path)
            .filter(col("year") == year)
        )

        log_tt(f"[Trades] Year {year}: reading TA partition...")
        ta_df = (
            spark.read.parquet(ta_path)
            .filter(col("year") == year)
        )

        # Drop TA columns that duplicate historic stuff we don't need from TA
        for c in ["vwap", "trade_count"]:
            if c in ta_df.columns:
                ta_df = ta_df.drop(c)

        hist_count = hist_df.count()
        ta_count = ta_df.count()

        log_tt(
            f"[Trades] Year {year}: "
            f"loaded {hist_count} historic rows, {ta_count} TA rows."
        )

        # Inner join on (symbol, timestamp, year) → historic + TA in one DF
        base_df = (
            hist_df.alias("h")
            .join(
                ta_df.alias("t"),
                on=["symbol", "timestamp", "year"],
                how="inner"
            )
        )

        joined_count = base_df.count()
        log_tt(f"[Trades] Year {year}: hist+TA join -> {joined_count} rows.")

        if base_df.rdd.isEmpty():
            log_tt(f"[Trades] Year {year}: joined DF empty; no trades to compute.")
            return

        # 2) Build trades using StrategyB (uses TA columns already present)
        log_tt(f"[Trades] Year {year}: building Strategy B trades from joined hist+TA...")
        strat_b = StrategyB(adx_min=20.0)  # min_vol is handled inside StrategyB.add_signals

        trades_sdf = strat_b.build_trades(base_df)

        # 3) Add strategy + year for partitioning / metadata
        trades_sdf = (
            trades_sdf
            .withColumn("strategy", F.lit("b"))
            .withColumn("year", F.lit(int(year)))
        )

        trades_count = trades_sdf.count()
        log_tt(f"[Trades] Year {year}: {trades_count} paired trades before write.")

        # 4) Write trades for year Y (per-year overwrite)
        log_tt(f"[Trades] Year {year}: writing trades to S3 (overwrite year partition)...")
        store.write_trades_for_year(trades_sdf, year)
        elapsed = time.time() - start_t

        log_tt(f"[Trades] Year {year}: trades written. Total time: {elapsed:.1f} s.")
        log_tt(f"[Trades] ----- Year {year}: end Strategy B trades build -----")


# =====================================================================
# TA STORE MANAGER
# =====================================================================

class TAStore_Manager:
    def __init__(self, spark):
        self.spark = spark

    def get_max_ta_timestamp(self, year, store):
        """
        Helper to find the latest timestamp in the existing TA partition for 'year'.
        Returns None if no data or error.
        """
        try:
            df = self.spark.read.parquet(store.ta_signals).filter(col("year") == year)
            # Efficiently get max timestamp
            row = df.agg(F.max("timestamp")).collect()
            if row:
                return row[0][0]
            return None
        except Exception as e:
            # Partition might not exist yet
            return None

    def ensure_ta_up_to_date(self):
        spark = self.spark
        store = S3ParquetStore(spark)

        historic_path = store.historic
        ta_path = store.ta_signals

        log_tt("[TA] Starting ensure_ta_up_to_date()")
        log_tt(f"[TA] Historic path: {historic_path}")
        log_tt(f"[TA] TA path: {ta_path}")

        try:
            h_df = spark.read.parquet(historic_path)
            hist_years = (
                h_df.select("year")
                .distinct()
                .rdd.map(lambda r: r["year"])
                .collect()
            )
            hist_years = sorted(list(set(hist_years)))
        except Exception:
            log_tt("[TA] Historic data not found. Exiting.")
            return

        log_tt(f"[TA] Historic years detected: {hist_years}")

        # 1) Make sure each historic year has some TA (cold-missing years)
        for year in hist_years:
            has_hist_year = store.year_partition_has_data(historic_path, year)

            if not has_hist_year:
                log_tt(f"[TA] Year {year} has no historic data; skipping TA.")
                continue

            has_ta_year = store.year_partition_has_data(ta_path, year)

            if not has_ta_year:
                log_tt(f"[TA] Year {year} missing in TA; computing TA for this year (Full Write)...")
                self.ensure_ta_for_year(year, store, hist_years)
            else:
                log_tt(f"[TA] Year {year} already has TA data.")

        # 2) Incremental Update for the latest year
        #    Check if we have new historic data that isn't in TA yet.
        if hist_years:
            last_year = max(hist_years)
            log_tt(f"[TA] Checking incremental updates for last year {last_year}...")

            # Check if TA is behind
            if self.ta_is_shorter_than_historic(last_year, store):
                # Try to find the cutoff date to append FROM
                max_ts = self.get_max_ta_timestamp(last_year, store)

                if max_ts:
                    log_tt(f"[TA] Last year {last_year} has data up to {max_ts}. Appending new rows...")
                    # Pass the cutoff so we only write rows AFTER this timestamp
                    self.ensure_ta_for_year(last_year, store, hist_years, incremental_cutoff=max_ts)
                else:
                    # If we couldn't get a max date (maybe empty?), do full overwrite
                    log_tt(f"[TA] Last year {last_year} seems empty or unreadable. Doing full overwrite.")
                    self.ensure_ta_for_year(last_year, store, hist_years)
            else:
                log_tt(f"[TA] Last year {last_year} TA count matches historic; no update needed.")

        log_tt("[TA] ensure_ta_up_to_date() finished.")

    def ensure_ta_for_year(self, year, store, hist_years, incremental_cutoff=None):
        """
        Per-year TA computation.

        Args:
            incremental_cutoff (datetime): If provided, we calculate TA for the whole year
                                           (to get correct windows) but only WRITE rows
                                           strictly greater than this timestamp (Append mode).
                                           If None, we Overwrite the whole year.
        """
        start_t = time.time()
        spark = self.spark
        historic_path = store.historic

        mode_str = "APPEND" if incremental_cutoff else "OVERWRITE"
        log_tt(f"[TA] ----- Year {year}: begin TA build ({mode_str}) -----")

        # 1) Decide warmup year (previous calendar year) if it exists
        warmup_year = year - 1

        # 2) Read historic data (Warmup + Target Year)
        #    We ALWAYS need the full history to calculate indicators like EMA/Ichimoku correctly,
        #    even if we only want to save the last few days.
        if warmup_year in hist_years:
            log_tt(f"[TA] Year {year}: using warmup year {warmup_year} from historic.")
            core_df = (
                spark.read.parquet(historic_path)
                .filter((col("year") == warmup_year) | (col("year") == year))
            )
        else:
            log_tt(f"[TA] Year {year}: no warmup year available; using only year={year}.")
            core_df = (
                spark.read.parquet(historic_path)
                .filter(col("year") == year)
            )

        # 3) Run TA calculation on that combined window
        ta_calc = calculate_ta(
            spark=spark,
            spark_df=core_df,
            startegy="base",
            adx_min=20.0,
            bb_length=21,
            bb_std=1.0,
        )

        log_tt(f"[TA] Year {year}: generating TA indicators...")
        df_with_ta = ta_calc.generate_strategy_signals_spark(
            sdf=core_df,
            strategy="base",
            adx_min=20.0,
            bb_length=21,
            bb_std=1.0,
        )

        # 4) Drop OHLCV, keep TA
        columns_to_drop = ["open", "high", "low", "close", "volume"]
        df_ta_only = df_with_ta.drop(*columns_to_drop)

        # 5) Filter for the target year
        df_ta_year = df_ta_only.filter(col("year") == year)

        # 6) IF INCREMENTAL: Filter only NEW rows and APPEND
        if incremental_cutoff:
            log_tt(f"[TA] Incremental: Filtering rows > {incremental_cutoff}")
            df_final = df_ta_year.filter(col("timestamp") > incremental_cutoff)

            # Count how many new rows
            # (Action triggers computation here)
            new_count = df_final.count()
            if new_count == 0:
                log_tt("[TA] No new rows found after cutoff. Skipping write.")
                return

            log_tt(f"[TA] Appending {new_count} new TA rows to {store.ta_signals}...")

            # Append to the existing partition
            (df_final.write
             .mode("append")
             .partitionBy("year")
             .parquet(store.ta_signals))

        else:
            # FULL OVERWRITE
            log_tt(f"[TA] Overwriting TA for year {year}...")
            store.write_ta_for_year(df_ta_year, year)

        elapsed = time.time() - start_t
        log_tt(f"[TA] Year {year}: TA {mode_str} complete. Total time: {elapsed:.1f} s.")
        log_tt(f"[TA] ----- Year {year}: end TA build -----")

    def ta_is_shorter_than_historic(self, year, store) -> bool:
        """
        Compare the number of rows in the historic vs TA partition.
        """
        spark = self.spark
        hist_path = store.historic
        ta_path = store.ta_signals

        if not store.year_partition_has_data(hist_path, year):
            return False

        # Count historic rows
        hist_count = (
            spark.read.parquet(hist_path)
            .filter(col("year") == year)
            .count()
        )

        # Count TA rows
        try:
            if not store.year_partition_has_data(ta_path, year):
                return True
            ta_count = (
                spark.read.parquet(ta_path)
                .filter(col("year") == year)
                .count()
            )
        except Exception:
            return True

        log_tt(f"[TA] Year {year}: historic={hist_count}, TA={ta_count}.")
        return ta_count < hist_count


# =====================================================================
# TECHNICAL INDICATOR CLASS (Fixed Ichimoku: No Look-Ahead)
# =====================================================================

class calculate_ta:
    """
    Purpose:
    Calculate TA indicators for downstream applications (Strategy and Backtest)
    """

    def __init__(
            self,
            spark,
            spark_df,
            startegy,
            adx_min,
            bb_length,
            bb_std,
    ):
        self.spark = spark
        self.sdf = spark_df
        self.startegy = startegy
        self.adx_min = adx_min
        self.bb_length = bb_length
        self.bb_std = bb_std

    def generate_strategy_signals_spark(
            self,
            sdf,
            strategy="base",
            adx_min=20.0,
            bb_length=21,
            bb_std=1.0
    ):
        df = self._std_cols(sdf).withColumn("timestamp", F.col("timestamp").cast("timestamp"))

        # Indicators
        df1 = self._add_ichimoku(df)  # <--- FIXED METHOD BELOW
        df2 = self._add_bbands(df1, bb_length, bb_std)
        df3 = self._add_hv(df2)

        df4 = self.add_rolling_median_trading_year(
            df3,
            source_col="H_Volatility30",
            out_col="MedianVolYear",
            rows=252,
            min_obs=63,
        )
        df5 = self.add_rolling_median_trading_quarter(
            df4,
            source_col="H_Volatility30",
            out_col="MedianVolQuarter",
            rows=63,
            min_obs=63,
        )

        df6 = self._add_macd_and_wilder_adx(df5)

        columns_to_drop = ["open", "high", "low", "close", "volume"]
        df_TA = df6.drop(*columns_to_drop)
        return df_TA

    # --- helpers ---
    @staticmethod
    def _std_cols(df):
        cols = {c.lower(): c for c in df.columns}
        need = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
        for n in need:
            if n not in cols:
                raise ValueError("DataFrame must have: symbol,timestamp,open,high,low,close,volume")
        return df.withColumnRenamed(cols["symbol"], "symbol") \
            .withColumnRenamed(cols["timestamp"], "timestamp") \
            .withColumnRenamed(cols["open"], "open") \
            .withColumnRenamed(cols["high"], "high") \
            .withColumnRenamed(cols["low"], "low") \
            .withColumnRenamed(cols["close"], "close") \
            .withColumnRenamed(cols["volume"], "volume")

    @staticmethod
    def add_rolling_median_trading_year(df, source_col="H_Volatility30",
                                        out_col="MedianVolYear", rows=252, min_obs=63):
        w = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-(rows - 1), 0)
        cnt = F.count(F.col(source_col)).over(w)
        med = F.expr(f"percentile_approx({source_col}, 0.5)").over(w)
        return df.withColumn(out_col, F.when(cnt >= F.lit(min_obs), med))

    @staticmethod
    def add_rolling_median_trading_quarter(df, source_col="H_Volatility30",
                                           out_col="MedianVolQuarter", rows=63, min_obs=63):
        w = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-(rows - 1), 0)
        cnt = F.count(F.col(source_col)).over(w)
        med = F.expr(f"percentile_approx({source_col}, 0.5)").over(w)
        return df.withColumn(out_col, F.when(cnt >= F.lit(min_obs), med))

    @staticmethod
    def wilder_adx_from_ohlc(pdf, period=14):
        pdf = pdf.sort_values("timestamp").reset_index(drop=True)
        h = pdf["high"].to_numpy(dtype=float)
        l = pdf["low"].to_numpy(dtype=float)
        c = pdf["close"].to_numpy(dtype=float)
        n = len(c)

        tr = np.full(n, np.nan)
        plus_dm = np.zeros(n)
        minus_dm = np.zeros(n)

        for i in range(1, n):
            tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
            up = h[i] - h[i - 1]
            down = l[i - 1] - l[i]
            plus_dm[i] = up if (up > down and up > 0) else 0.0
            minus_dm[i] = down if (down > up and down > 0) else 0.0

        tr14 = np.full(n, np.nan)
        pdm14 = np.full(n, np.nan)
        mdm14 = np.full(n, np.nan)

        if n >= period + 1:
            tr14[period] = np.nansum(tr[1:period + 1])
            pdm14[period] = np.nansum(plus_dm[1:period + 1])
            mdm14[period] = np.nansum(minus_dm[1:period + 1])

            for i in range(period + 1, n):
                tr14[i] = tr14[i - 1] - (tr14[i - 1] / period) + tr[i]
                pdm14[i] = pdm14[i - 1] - (pdm14[i - 1] / period) + plus_dm[i]
                mdm14[i] = mdm14[i - 1] - (mdm14[i - 1] / period) + minus_dm[i]

        pdi = 100.0 * (pdm14 / tr14)
        mdi = 100.0 * (mdm14 / tr14)
        dx = 100.0 * np.abs(pdi - mdi) / (pdi + mdi)

        adx = np.full(n, np.nan)
        adx_start = 2 * period
        if n > adx_start:
            first_dx_avg = np.nanmean(dx[period + 1:adx_start + 1])
            adx[adx_start] = first_dx_avg
            for i in range(adx_start + 1, n):
                adx[i] = ((adx[i - 1] * (period - 1)) + dx[i]) / period

        out = pdf[["symbol", "timestamp"]].copy()
        out["pdi"] = pdi
        out["mdi"] = mdi
        out["dx"] = dx
        out["adx"] = adx
        return out

    # =======================================================
    # ICHIMOKU CORRECTION: NO LOOK-AHEAD
    # =======================================================
    @staticmethod
    def _add_ichimoku(df):
        w9 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-8, 0)
        w26 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-25, 0)
        w52 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-51, 0)

        c9 = F.count(F.lit(1)).over(w9)
        c26 = F.count(F.lit(1)).over(w26)
        c52 = F.count(F.lit(1)).over(w52)

        tenkan_raw = (F.max("high").over(w9) + F.min("low").over(w9)) / F.lit(2.0)
        kijun_raw = (F.max("high").over(w26) + F.min("low").over(w26)) / F.lit(2.0)
        span_b0 = (F.max("high").over(w52) + F.min("low").over(w52)) / F.lit(2.0)

        tenkan = F.when(c9 >= 9, tenkan_raw)
        kijun = F.when(c26 >= 26, kijun_raw)

        # CORRECT: Chikou Span is just Current Close (conceptually plotted backwards)
        chikou = F.col("close")

        # CORRECT: Cloud (Senkou A/B) is calculated from past data and shifted forward.
        # So for TODAY's cloud, we look 26 bars ago.
        # We use F.lag(..., 26) instead of F.lead.
        senkou_a_val = (tenkan_raw + kijun_raw) / 2.0
        senkou_a = F.lag(senkou_a_val, 26).over(Window.partitionBy("symbol").orderBy("timestamp"))
        senkou_b = F.lag(span_b0, 26).over(Window.partitionBy("symbol").orderBy("timestamp"))

        return (df
                .withColumn("tenkan_sen", tenkan)
                .withColumn("kijun_sen", kijun)
                .withColumn("senkou_span_a", senkou_a)
                .withColumn("senkou_span_b", senkou_b)
                .withColumn("chikou_span", chikou)
                )

    @staticmethod
    def _add_bbands(df, length, std_mult):
        w = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-(length - 1), 0)
        cnt = F.count(F.lit(1)).over(w)

        ma = F.avg("close").over(w)
        sd = F.stddev_samp("close").over(w)

        mid = F.when(cnt >= length, ma)
        low = F.when(cnt >= length, ma - F.lit(std_mult) * sd)
        up = F.when(cnt >= length, ma + F.lit(std_mult) * sd)

        return (df
                .withColumn("bb_middle", mid)
                .withColumn("bb_lower", low)
                .withColumn("bb_upper", up)
                )

    @staticmethod
    def _add_hv(df):
        w = Window.partitionBy("symbol").orderBy("timestamp")
        prev_close = F.lag("close", 1).over(w)
        log_r = F.log(F.col("close") / prev_close)

        def hv_col(win):
            wwin = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-(win - 1), 0)
            cnt = F.count(F.lit(1)).over(wwin)
            std = F.stddev_samp(log_r).over(wwin)
            return F.when(cnt >= win, std * F.lit(np.sqrt(252.0)))

        return (df
                .withColumn("H_Volatility7", hv_col(7))
                .withColumn("H_Volatility30", hv_col(30))
                .withColumn("H_Volatility120", hv_col(120))
                )

    @staticmethod
    def _add_macd_and_wilder_adx(df, period=14):
        def _per_symbol(pdf):
            pdf = pdf.sort_values("timestamp").reset_index(drop=True)
            close = pd.Series(pdf["close"])
            ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
            ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
            adx_df = calculate_ta.wilder_adx_from_ohlc(pdf, period=period)

            out = pdf[["symbol", "timestamp"]].copy()
            out["MACD"] = macd.to_numpy()
            out["signal"] = signal.to_numpy()
            out["adx"] = adx_df["adx"].to_numpy()
            return out

        macd_adx = df.groupBy("symbol").applyInPandas(_per_symbol, schema="""
            symbol string,
            timestamp timestamp,
            MACD double,
            signal double,
            adx double
        """)

        return df.join(macd_adx, on=["symbol", "timestamp"], how="left")

