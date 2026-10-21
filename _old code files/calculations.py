from pyspark.sql import functions as F
from pyspark.sql.window import Window
import numpy as np
import pandas as pd


"""
Purpose:
Calculate TA indicators for downstream apllications (Strategy and Backtest)
"""

class calculate_ta:
    """Functions to calculate Technical Analisis Indicators"""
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

    # --- Main function ---
    def generate_strategy_signals_spark(
            self,
            sdf,
            strategy="base",  # "base", "A", "B", "C"
            adx_min=20.0,
            bb_length=21,
            bb_std=1.0
    ):
        """
        Input Spark DF columns (case-insensitive): symbol, timestamp, open, high, low, close, volume
        Returns Spark DF with:
          buy_signal (boolean), exit_signal (boolean),
          MACD, signal, adx, bb_lower, bb_middle, bb_upper,
          H_Volatility7/30/120, senkou_span_a/b, tenkan_sen, kijun_sen, chikou_span
        """
        df = self._std_cols(sdf).withColumn("timestamp", F.col("timestamp").cast("timestamp"))

        # Indicators
        df1 = self._add_ichimoku(df)
        df2 = self._add_bbands(df1, bb_length, bb_std)
        df3 = self._add_hv(df2)

        # 2) your rolling medians on the 30-day vol
        df4 = self.add_rolling_median_trading_year(df3, source_col="H_Volatility30", out_col="MedianVolYear",
                                                           rows=252,
                                                           min_obs=63)
        df5 = self.add_rolling_median_trading_quarter(df4, source_col="H_Volatility30",
                                                              out_col="MedianVolQuarter", rows=63, min_obs=63)

        df6 = self._add_macd_and_wilder_adx(df5)
        
        
        
        return df6

        
    def strategy_find_ee(
            self,
            sdf,
            strategy="base",
            adx_min=20.0,
            min_vol = 41.0,
    ):
        """
        Find entry (buy) and exit signals for a chosen strategy.

        Assumes sdf already has columns:
          MACD, signal, adx, bb_middle,
          close, senkou_span_a, senkou_span_b,
          tenkan_sen, kijun_sen, chikou_span,
          MedianVolYear, MedianVolQuarter

        Returns sdf with:
          buy_signal (boolean), exit_signal (boolean)
        """
        # Window by symbol / time
        w_order = Window.partitionBy("symbol").orderBy("timestamp")

        # ---- Buy rules ----
        # MACD cross up: (prev MACD < prev signal) & (curr MACD > curr signal)
        prev_macd = F.lag("MACD", 1).over(w_order)
        prev_signal = F.lag("signal", 1).over(w_order)

        cross_up = (prev_macd < prev_signal) & (F.col("MACD") > F.col("signal"))
        adx_ok = F.col("adx") >= F.lit(float(adx_min))
        vol_ok = F.col("MedianVolYear") >= F.lit(float(min_vol))

        strat = strategy.lower().strip()
        valid = {"base", "a", "b", "c"}
        if strat not in valid:
            raise ValueError("strategy must be one of 'base','A','B','C'")

        base_ok = cross_up & adx_ok & vol_ok

        # Choose strategy variant
        if strat == "base":
            buy_expr = base_ok
        elif strat == "a":
            # price above both senkou spans (above kumo)
            buy_expr = (
                    base_ok &
                    (F.col("close") > F.col("senkou_span_a")) &
                    (F.col("close") > F.col("senkou_span_b"))
            )
        elif strat == "b":
            # chikou (lagging span) above price 26 bars ago
            price_26_ago = F.lag("close", 26).over(w_order)
            buy_expr = base_ok & (F.col("chikou_span") > price_26_ago)
        else:  # "c"
            buy_expr = base_ok & (F.col("tenkan_sen") > F.col("kijun_sen"))

        # ---- Exit rule: cross below BB middle ----
        prev_close = F.lag("close", 1).over(w_order)
        prev_mid = F.lag("bb_middle", 1).over(w_order)
        exit_expr = (prev_close > prev_mid) & (F.col("close") < F.col("bb_middle"))

        # Add columns to the given sdf
        out = (
            sdf
            .withColumn("buy_signal", buy_expr.cast("boolean"))
            .withColumn("exit_signal", exit_expr.cast("boolean"))
        )

        return out

    # --- helpers: safe column access / standardize names / calculate TA indicators ---
    @staticmethod
    def _std_cols(df):
        cols = {c.lower(): c for c in df.columns}
        need = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
        for n in need:
            if n not in cols:
                raise ValueError("Input DataFrame must have columns: symbol,timestamp,open,high,low,close,volume")
        return df.withColumnRenamed(cols["symbol"], "symbol") \
            .withColumnRenamed(cols["timestamp"], "timestamp") \
            .withColumnRenamed(cols["open"], "open") \
            .withColumnRenamed(cols["high"], "high") \
            .withColumnRenamed(cols["low"], "low") \
            .withColumnRenamed(cols["close"], "close") \
            .withColumnRenamed(cols["volume"], "volume")

    @staticmethod
    def add_rolling_median_trading_year(
            df,
            source_col="H_Volatility30",
            out_col="MedianVolYear",
            rows=252,  # trading year (rows, not calendar days)
            min_obs=63  # require at least this many non-null values before emitting a median
    ):
        w = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-(rows - 1), 0)
        cnt = F.count(F.col(source_col)).over(w)
        med = F.expr(f"percentile_approx({source_col}, 0.5)").over(w)
        return df.withColumn(out_col, F.when(cnt >= F.lit(min_obs), med))

    @staticmethod
    def add_rolling_median_trading_quarter(
            df,
            source_col="H_Volatility30",
            out_col="MedianVolQuater",
            rows=63,  # trading quarter (rows, not calendar days)
            min_obs=63  # require at least this many non-null values before emitting a median
    ):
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
            # seed with sums over the first 'period' true bars (1..period)
            tr14[period] = np.nansum(tr[1:period + 1])
            pdm14[period] = np.nansum(plus_dm[1:period + 1])
            mdm14[period] = np.nansum(minus_dm[1:period + 1])

            # Wilder smoothing forward
            for i in range(period + 1, n):
                tr14[i] = tr14[i - 1] - (tr14[i - 1] / period) + tr[i]
                pdm14[i] = pdm14[i - 1] - (pdm14[i - 1] / period) + plus_dm[i]
                mdm14[i] = mdm14[i - 1] - (mdm14[i - 1] / period) + minus_dm[i]

        pdi = 100.0 * (pdm14 / tr14)
        mdi = 100.0 * (mdm14 / tr14)
        dx = 100.0 * np.abs(pdi - mdi) / (pdi + mdi)

        adx = np.full(n, np.nan)
        adx_start = 2 * period  # first ADX index (0-based) after averaging first 'period' DXs
        if n > adx_start:
            # average of the first 'period' DX values (period+1 .. 2*period)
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

    # --- Ichimoku in pure Spark (classic settings 9/26/52) ---
    @staticmethod
    def _add_ichimoku(df):
        w9 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-8, 0)
        w26 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-25, 0)
        w52 = Window.partitionBy("symbol").orderBy("timestamp").rowsBetween(-51, 0)

        # window counts
        c9 = F.count(F.lit(1)).over(w9)
        c26 = F.count(F.lit(1)).over(w26)
        c52 = F.count(F.lit(1)).over(w52)

        tenkan_raw = (F.max("high").over(w9) + F.min("low").over(w9)) / F.lit(2.0)
        kijun_raw = (F.max("high").over(w26) + F.min("low").over(w26)) / F.lit(2.0)
        span_b0 = (F.max("high").over(w52) + F.min("low").over(w52)) / F.lit(2.0)

        tenkan = F.when(c9 >= 9, tenkan_raw)
        kijun = F.when(c26 >= 26, kijun_raw)

        # Chikou = close shifted back 26
        chikou = F.lead("close", 26).over(Window.partitionBy("symbol").orderBy("timestamp"))

        # Project Senkou forward 26; they’ll be null near the tail automatically
        senkou_a = F.lead(((tenkan_raw + kijun_raw) / 2.0), 26).over(Window.partitionBy("symbol").orderBy("timestamp"))
        senkou_b = F.lead(span_b0, 26).over(Window.partitionBy("symbol").orderBy("timestamp"))

        # Optional: also demand full windows for the *source* of spans
        senkou_a = F.when((c9 >= 9) & (c26 >= 26), senkou_a)
        senkou_b = F.when(c52 >= 52, senkou_b)

        return (df
                .withColumn("tenkan_sen", tenkan)
                .withColumn("kijun_sen", kijun)
                .withColumn("senkou_span_a", senkou_a)
                .withColumn("senkou_span_b", senkou_b)
                .withColumn("chikou_span", chikou)
                )

    # --- Bollinger Bands (Spark windows) ---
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

    # --- Historical Volatility (Spark windows on log returns) ---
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

    # --- MACD & ADX via group applyInPandas (per-symbol, sorted) ---
    @staticmethod
    def _add_macd_and_wilder_adx(df, period=14):
        def _per_symbol(pdf):
            # make sure each symbol's data is in time order
            pdf = pdf.sort_values("timestamp").reset_index(drop=True)

            # --- MACD with warm-up NaNs (true to pandas/TA-Lib style) ---
            close = pd.Series(pdf["close"])
            ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
            ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()

            # --- Wilder ADX (seeded sums; TA-Lib-like) ---
            adx_df = calculate_ta.wilder_adx_from_ohlc(pdf, period=period)  # must be defined in scope

            out = pdf[["symbol", "timestamp"]].copy()
            out["MACD"] = macd.to_numpy()
            out["signal"] = signal.to_numpy()
            out["adx"] = adx_df["adx"].to_numpy()
            return out

        # compute per-symbol indicators
        macd_adx = df.groupBy("symbol").applyInPandas(_per_symbol, schema="""
            symbol string,
            timestamp timestamp,
            MACD double,
            signal double,
            adx double
        """)

        # join back to the FULL df so prior columns (ichimoku/bbands/HV, etc.) are preserved
        return df.join(macd_adx, on=["symbol", "timestamp"], how="left")