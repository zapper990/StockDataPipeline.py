# strategies.py
from __future__ import annotations
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType,
    DoubleType, IntegerType, BooleanType
)
import pandas as pd
import numpy as np


class StrategyB:
    """
    Stateless helper for strategy 'b'.
    """

    def __init__(self, adx_min: float = 20.0):
        self.adx_min = adx_min

    # ------------------------------------------------------------------
    # 1) Compute bar-level signals (enter / exit)
    # ------------------------------------------------------------------
    def add_signals(
            self,
            sdf,
            adx_min=20.0,
            min_vol=None,  # Default is None
    ):
        """
        Find entry (buy) and exit signals for a chosen strategy.
        """
        w_order = Window.partitionBy("symbol").orderBy("timestamp")

        # ---- Buy rules ----
        prev_macd = F.lag("MACD", 1).over(w_order)
        prev_signal = F.lag("signal", 1).over(w_order)

        cross_up = (prev_macd < prev_signal) & (F.col("MACD") > F.col("signal"))
        adx_ok = F.col("adx") >= F.lit(float(adx_min))

        # FIX: Handle None safely
        if min_vol is None:
            vol_ok = F.lit(True)  # Always pass if no filter
        else:
            vol_ok = F.col("vol_yearly_median") >= F.lit(float(min_vol))

        base_ok = cross_up & adx_ok & vol_ok

        price_26_ago = F.lag("close", 26).over(w_order)
        buy_expr = base_ok & (F.col("chikou_span") > price_26_ago)

        # ---- Exit rule: cross below BB middle ----
        prev_close = F.lag("close", 1).over(w_order)
        prev_mid = F.lag("bb_middle", 1).over(w_order)
        exit_expr = (prev_close > prev_mid) & (F.col("close") < F.col("bb_middle"))

        out = (
            sdf
            .withColumn("buy_signal", buy_expr.cast("boolean"))
            .withColumn("exit_signal", exit_expr.cast("boolean"))
        )

        return out

    # ------------------------------------------------------------------
    # 2) Convert bar-level signals → paired trades
    # ------------------------------------------------------------------
    def build_trades(self, sdf_with_ta: DataFrame) -> DataFrame:
        """
        Full pipeline:
          (historic + TA) → enter/exit flags → grouped by symbol →
          applyInPandas → trades DataFrame
        """

        # FIX: Pass None explicitly (or remove min_vol arg to use default)
        flagged = self.add_signals(sdf_with_ta, adx_min=self.adx_min, min_vol=None)

        entr_exit = flagged.select(
            "symbol",
            "timestamp",
            "close",
            "vol_yearly_median",
            "vol_z_score",
            "buy_signal",
            "exit_signal",
        )

        trades_sdf = (
            entr_exit
            .groupBy("symbol")
            .applyInPandas(
                self.pair_enter_exit,
                schema=self.trade_schema
            )
        )

        return trades_sdf

    @staticmethod
    def pair_enter_exit(pdf_stock_data: pd.DataFrame) -> pd.DataFrame:
        """
        Pair Entries and Exits together for a single symbol.
        """
        pdf_stock_data = pdf_stock_data.sort_values("timestamp").reset_index(drop=True)

        cols = [
            "symbol",
            "entry_date",
            "exit_date",
            "entry_price",
            "exit_price",
            "volatility",
            "vol_z_score",
            "bars_held_day",
            "is_open",
            "unrealized_pnl_pct",
            "strategy"
        ]

        if pdf_stock_data.empty:
            return pd.DataFrame(columns=cols)

        symbol = pdf_stock_data["symbol"].iloc[0]

        buy_signals = pdf_stock_data["buy_signal"]
        exit_signals = pdf_stock_data["exit_signal"]
        vol_data = pdf_stock_data["vol_yearly_median"]
        z_data = pdf_stock_data["vol_z_score"]

        in_position = False
        entry_price = 0.0
        entry_date = None
        entry_idx = None
        entry_vol = 0.0
        entry_z = 0.0

        trades = []

        for i in range(len(pdf_stock_data)):
            current_price = pdf_stock_data["close"].iloc[i]
            current_date = pdf_stock_data["timestamp"].iloc[i]
            current_index = i

            # Entry
            if buy_signals.iloc[i] and not in_position and not pd.isna(current_price):
                entry_price = current_price
                entry_date = current_date
                entry_idx = current_index
                entry_vol = vol_data.iloc[i]
                entry_z = z_data.iloc[i]
                in_position = True

            # Exit
            elif exit_signals.iloc[i] and in_position and not pd.isna(current_price):
                bars_held = current_index - entry_idx

                trades.append({
                    "symbol": symbol,
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "entry_price": entry_price,
                    "exit_price": current_price,
                    "volatility": entry_vol,
                    "vol_z_score": entry_z,
                    "bars_held_day": bars_held,
                    "is_open": False,
                    "unrealized_pnl_pct": np.nan,
                    "strategy": "StrategyB"
                })

                in_position = False
                entry_price = 0.0
                entry_date = None
                entry_idx = None
                entry_vol = 0.0
                entry_z = 0.0

        # Handle still-open trade
        if in_position and entry_date is not None:
            last_index = len(pdf_stock_data) - 1
            last_price = pdf_stock_data["close"].iloc[last_index]
            bars_held = last_index - entry_idx

            trades.append({
                "symbol": symbol,
                "entry_date": entry_date,
                "exit_date": None,
                "entry_price": entry_price,
                "exit_price": np.nan,
                "volatility": entry_vol,
                "vol_z_score": entry_z,
                "bars_held_day": bars_held,
                "is_open": True,
                "unrealized_pnl_pct": (last_price - entry_price) / entry_price,
                "strategy": "StrategyB"
            })

        if not trades:
            pdf_trades = pd.DataFrame(columns=cols)
        else:
            pdf_trades = pd.DataFrame(trades, columns=cols)

        pdf_trades = pdf_trades.astype({
            "symbol": "object",
            "entry_date": "datetime64[ns]",
            "exit_date": "datetime64[ns]",
            "entry_price": "float64",
            "exit_price": "float64",
            "volatility": "float64",
            "vol_z_score": "float64",
            "bars_held_day": "int64",
            "is_open": "bool",
            "unrealized_pnl_pct": "float64",
            "strategy": "object"
        })

        return pdf_trades

    trade_schema = StructType([
        StructField("symbol", StringType(), False),
        StructField("entry_date", TimestampType(), False),
        StructField("exit_date", TimestampType(), True),
        StructField("entry_price", DoubleType(), False),
        StructField("exit_price", DoubleType(), True),
        StructField("volatility", DoubleType(), True),
        StructField("vol_z_score", DoubleType(), True),
        StructField("bars_held_day", IntegerType(), False),
        StructField("is_open", BooleanType(), False),
        StructField("unrealized_pnl_pct", DoubleType(), True),
        StructField("strategy", StringType(), False),
    ])