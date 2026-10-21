# strategies.py
from __future__ import annotations

from numba.core.types import Object
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType,
    DoubleType, IntegerType, BooleanType,
    ArrayType, DateType,
)
import pandas as pd
import numpy as np


class StrategyB:
    """
    Stateless helper for strategy 'b'.
    """

    def __init__(self, adx_min: float = 20.0):
        self.adx_min = adx_min

    def pair_enter_exit(self, pdf_stock_data: pd.DataFrame) -> pd.DataFrame:
        # 1. Ensure Sort and Schema Setup FINAL GAURD to make sure data is ordered by time.
        pdf_stock_data = pdf_stock_data.sort_values("timestamp").reset_index(drop=True)

        cols = [
            "symbol", "entry_date", "exit_date", "entry_price", "exit_price",
            "volatility", "market_z", "mkt_center", "mkt_scale",
            "self_z", "self_center", "self_scale",
            "atr", "bars_held_day",
            "is_open", "pnl_pct", "strategy"
        ]

        if pdf_stock_data.empty:
            return pd.DataFrame(columns=cols)

        # 2. Internal Signal Generation (Bridges the Gap and Prevents KeyErrors)
        pdf_stock_data['buy_signal'] = (
                (pdf_stock_data['MACD'] > pdf_stock_data['signal']) &
                (pdf_stock_data['MACD'].shift(1) <= pdf_stock_data['signal'].shift(1)) &
                (pdf_stock_data['adx'] >= 20.0) &
                (pdf_stock_data['chikou_span'] > pdf_stock_data['close'].shift(26))
        )

        pdf_stock_data['exit_signal'] = (
                (pdf_stock_data['close'].shift(1) > pdf_stock_data['bb_middle'].shift(1)) &
                (pdf_stock_data['close'] < pdf_stock_data['bb_middle'])
        )

        # 3. Initialize Tracking Variables
        symbol = pdf_stock_data["symbol"].iloc[0]
        in_position = False
        entry_data = {}
        trades = []

        # 4. Sequential Matching Loop
        for i in range(len(pdf_stock_data)):
            row = pdf_stock_data.iloc[i]

            # ENTRY LOGIC
            if row['buy_signal'] and not in_position and not pd.isna(row['close']):
                entry_data = {
                    "symbol": symbol,
                    "entry_date": row['timestamp'],
                    "entry_idx": i,
                    "entry_price": row['close'],
                    "volatility": row.get('vol_yearly_median', 0.0),
                    # Capture Context at moment of entry
                    "market_z": row.get('market_z', 0.0),
                    "mkt_center": row.get('mkt_center', 0.0),
                    "mkt_scale": row.get('mkt_scale', 0.0),
                    "self_z": row.get('self_z', 0.0),
                    "self_center": row.get('self_center', 0.0),
                    "self_scale": row.get('self_scale', 0.0),
                    "atr": row.get('atr', 0.0),
                    "strategy": "StrategyB"
                }
                in_position = True

            # EXIT LOGIC
            elif row['exit_signal'] and in_position and not pd.isna(row['close']):
                trades.append({
                    **entry_data,
                    "exit_date": row['timestamp'],
                    "exit_price": row['close'],
                    "bars_held_day": i - entry_data['entry_idx'],
                    "is_open": False,
                    "pnl_pct": (row['close'] - entry_data['entry_price']) / entry_data['entry_price']
                })
                in_position = False

        # 5. Handle Final Open Trade
        if in_position:
            last_row = pdf_stock_data.iloc[-1]
            trades.append({
                **entry_data,
                "exit_date": None,
                "exit_price": np.nan,
                "bars_held_day": (len(pdf_stock_data) - 1) - entry_data['entry_idx'],
                "is_open": True,
                "pnl_pct": (last_row['close'] - entry_data['entry_price']) / entry_data['entry_price']
            })

        # 6. Cleanup DataFrame and Type Casting
        pdf_trades = pd.DataFrame(trades, columns=cols)

        # Remove entry_idx helper before returning
        if "entry_idx" in pdf_trades.columns:
            pdf_trades = pdf_trades.drop(columns=["entry_idx"])

        return pdf_trades.astype({
            "symbol": "object", "entry_price": "float64", "exit_price": "float64",
            "volatility": "float64", "market_z": "float64", "is_open": "bool",
            "pnl_pct": "float64", "strategy": "object"
        })
    TRADE_SCHEMA_BASE = StructType([
        StructField("symbol", StringType(), False),
        StructField("entry_date", TimestampType(), False),
        StructField("exit_date", TimestampType(), True),
        StructField("entry_price", DoubleType(), False),
        StructField("exit_price", DoubleType(), True),
        StructField("volatility", DoubleType(), True),
        StructField("market_z", DoubleType(), True),
        StructField("mkt_center", DoubleType(), True),
        StructField("mkt_scale", DoubleType(), True),
        StructField("self_z", DoubleType(), True),
        StructField("self_center", DoubleType(), True),
        StructField("self_scale", DoubleType(), True),
        StructField("atr", DoubleType(), True),
        StructField("bars_held_day", IntegerType(), False),
        StructField("is_open", BooleanType(), False),
        StructField("pnl_pct", DoubleType(), True),
        StructField("strategy", StringType(), False),
    ])

# ============================================================
# STRATEGY B - PYRAMID VERSION (StrategyB stays unchanged)
# ============================================================

class StrategyB_Pyramid:
    """
    StrategyB_Pyramid (top-level class)

    Purpose:
      - Same entry/exit idea as StrategyB
      - Adds time-based pyramiding using a fixed schedule (baseline)
      - Emits:
          1) standard trade row columns (symbol/entry/exit/prices/z/atr/etc)
          2) snapshot milestone arrays: day5/day10/day15/day20/day30/day35
          3) pyramid_events: array<struct> for ENTRY/ADD/SNAPSHOT/EXIT including:
              - add_count, qty_delta, position_qty, avg_entry_after

    Notes:
      - pnl_pct is a FRACTION (0.10 = +10%) consistent with your StrategyB code.
      - Adds are executed at the bar CLOSE (same-day fill assumption).
      - We keep StrategyB unchanged; this class is independent.
    """

    def __init__(self, adx_min: float = 20.0, schedule: "PyramidSchedule | None" = None):
        self.adx_min = adx_min
        self.schedule = schedule or PyramidSchedule()

    def pair_enter_exit(self, pdf_stock_data: pd.DataFrame) -> pd.DataFrame:
        # ============================================================
        # 1) Sort data to guarantee sequential behavior
        # ============================================================
        pdf_stock_data = pdf_stock_data.sort_values("timestamp").reset_index(drop=True)

        cols = [
            "symbol", "entry_date", "exit_date", "entry_price", "exit_price",
            "volatility", "market_z", "mkt_center", "mkt_scale",
            "self_z", "self_center", "self_scale",
            "atr", "bars_held_day",
            "is_open", "pnl_pct", "strategy",

            # NEW: BB midline captured on entry bar
            "bb_middle_entry",

            "day5_array", "day10_array", "day15_array", "day20_array", "day30_array", "day35_array",
            "pyramid_events",
        ]

        if pdf_stock_data.empty:
            return pd.DataFrame(columns=cols)

        # ============================================================
        # 2) Signals (pyramid variant adds your market_z filter)
        # ============================================================
        pdf_stock_data["buy_signal"] = (
            (pdf_stock_data["MACD"] > pdf_stock_data["signal"]) &
            (pdf_stock_data["MACD"].shift(1) <= pdf_stock_data["signal"].shift(1)) &
            (pdf_stock_data["adx"] >= float(self.adx_min)) &
            (pdf_stock_data["chikou_span"] > pdf_stock_data["close"].shift(26)) &
            (pdf_stock_data["market_z"] > 1)
        )

        pdf_stock_data["exit_signal"] = (
            (pdf_stock_data["close"].shift(1) > pdf_stock_data["bb_middle"].shift(1)) &
            (pdf_stock_data["close"] < pdf_stock_data["bb_middle"])
        )

        # ============================================================
        # 3) State variables
        # ============================================================
        symbol = str(pdf_stock_data["symbol"].iloc[0]).upper()

        in_position = False
        entry_idx = None
        entry_data = None

        # pyramiding state (resets each trade)
        position_qty = 0.0
        add_count = 0
        avg_entry = None  # weighted avg entry after adds
        next_sched_ptr = 0  # index into schedule.steps

        trades = []

        # Snapshot array format (your analysis anchors)
        # [Open, Close, Volatility, self_z, self_center, self_scale, atr, position_qty]
        def make_day_array(r: pd.Series, pos_qty: float):
            return [
                float(r.get("open", np.nan)),
                float(r.get("close", np.nan)),
                float(r.get("vol_yearly_median", np.nan)),
                float(r.get("self_z", np.nan)),
                float(r.get("self_center", np.nan)),
                float(r.get("self_scale", np.nan)),
                float(r.get("atr", np.nan)),
                float(pos_qty),
            ]

        # ============================================================
        # 4) Sequential scan
        # ============================================================
        for i in range(len(pdf_stock_data)):
            row = pdf_stock_data.iloc[i]
            close = row.get("close")

            # ----------------------------
            # ENTRY
            # ----------------------------
            if bool(row.get("buy_signal")) and (not in_position) and (not pd.isna(close)):
                in_position = True
                entry_idx = i
                next_sched_ptr = 0

                position_qty = 0.0
                add_count = 0
                avg_entry = None

                entry_data = {
                    "symbol": symbol,
                    "entry_date": row["timestamp"],
                    "entry_idx": i,
                    "entry_price": float(close),
                    "volatility": row.get("vol_yearly_median", 0.0),

                    "market_z": row.get("market_z", 0.0),
                    "mkt_center": row.get("mkt_center", 0.0),
                    "mkt_scale": row.get("mkt_scale", 0.0),
                    "self_z": row.get("self_z", 0.0),
                    "self_center": row.get("self_center", 0.0),
                    "self_scale": row.get("self_scale", 0.0),
                    "atr": row.get("atr", 0.0),

                    # NEW
                    "bb_middle_entry": float(row.get("bb_middle", np.nan)),

                    "strategy": "StrategyB_PYRAMID",
                    "day5_array": None, "day10_array": None, "day15_array": None,
                    "day20_array": None, "day30_array": None, "day35_array": None,
                    "pyramid_events": [],
                }

                # Apply day 0 sizing immediately (ENTRY)
                qty_delta = float(self.schedule.qty_for_day(0))
                if qty_delta > 0:
                    exec_px = float(close)  # fill assumption: close
                    position_qty = qty_delta
                    avg_entry = exec_px

                    entry_data["pyramid_events"].append(
                        PyramidEventBuilder.make_event(
                            day=0,
                            row=row.to_dict(),
                            event_type="ENTRY",
                            qty_delta=qty_delta,
                            position_qty=position_qty,
                            add_count=add_count,
                            avg_entry_after=avg_entry,
                        )
                    )

                # Always record a day-0 snapshot (handy for analysis)
                entry_data["pyramid_events"].append(
                    PyramidEventBuilder.make_event(
                        day=0,
                        row=row.to_dict(),
                        event_type="SNAPSHOT",
                        qty_delta=0.0,
                        position_qty=position_qty,
                        add_count=add_count,
                        avg_entry_after=avg_entry,
                    )
                )

            # ----------------------------
            # IN POSITION: scheduled ADDs + milestone snapshots
            # ----------------------------
            if in_position and entry_data is not None and entry_idx is not None:
                day_offset = i - entry_idx

                # (A) Execute scheduled ADD if we hit the next schedule day
                if next_sched_ptr < len(self.schedule.steps):
                    sched_day, sched_qty = self.schedule.steps[next_sched_ptr]

                    # Skip day 0 because entry handled separately
                    if day_offset == sched_day and sched_day != 0 and (not pd.isna(close)):
                        exec_px = float(close)

                        # weighted avg entry update
                        if position_qty <= 0 or avg_entry is None:
                            avg_entry = exec_px
                            position_qty = float(sched_qty)
                        else:
                            new_qty = position_qty + float(sched_qty)
                            avg_entry = (avg_entry * position_qty + exec_px * float(sched_qty)) / new_qty
                            position_qty = new_qty

                        add_count += 1

                        entry_data["pyramid_events"].append(
                            PyramidEventBuilder.make_event(
                                day=day_offset,
                                row=row.to_dict(),
                                event_type="ADD",
                                qty_delta=float(sched_qty),
                                position_qty=position_qty,
                                add_count=add_count,
                                avg_entry_after=avg_entry,
                            )
                        )

                        next_sched_ptr += 1

                # (B) Record snapshot milestones
                if day_offset in (5, 10, 15, 20, 30, 35):
                    entry_data[f"day{day_offset}_array"] = make_day_array(row, position_qty)

                    entry_data["pyramid_events"].append(
                        PyramidEventBuilder.make_event(
                            day=day_offset,
                            row=row.to_dict(),
                            event_type="SNAPSHOT",
                            qty_delta=0.0,
                            position_qty=position_qty,
                            add_count=add_count,
                            avg_entry_after=avg_entry,
                        )
                    )

            # ----------------------------
            # EXIT
            # ----------------------------
            if bool(row.get("exit_signal")) and in_position and (not pd.isna(close)) and entry_data is not None and entry_idx is not None:
                exit_px = float(close)
                bars_held = i - entry_idx

                # pyramiding-aware pnl: use avg_entry if available
                if avg_entry is not None and avg_entry > 0:
                    pnl_frac = (exit_px - avg_entry) / avg_entry
                else:
                    pnl_frac = (exit_px - float(entry_data["entry_price"])) / float(entry_data["entry_price"])

                # EXIT event (flatten size)
                entry_data["pyramid_events"].append(
                    PyramidEventBuilder.make_event(
                        day=bars_held,
                        row=row.to_dict(),
                        event_type="EXIT",
                        qty_delta=0.0,
                        position_qty=0.0,
                        add_count=add_count,
                        avg_entry_after=None,
                    )
                )

                trades.append({
                    **entry_data,
                    "exit_date": row["timestamp"],
                    "exit_price": exit_px,
                    "bars_held_day": bars_held,
                    "is_open": False,
                    "pnl_pct": float(pnl_frac),
                })

                # reset state
                in_position = False
                entry_idx = None
                entry_data = None
                position_qty = 0.0
                add_count = 0
                avg_entry = None
                next_sched_ptr = 0

        # ============================================================
        # 5) Final open trade
        # ============================================================
        if in_position and entry_data is not None and entry_idx is not None:
            last_row = pdf_stock_data.iloc[-1]
            last_close = float(last_row.get("close", np.nan))
            bars_held = (len(pdf_stock_data) - 1) - entry_idx

            if not np.isnan(last_close):
                if avg_entry is not None and avg_entry > 0:
                    pnl_frac = (last_close - avg_entry) / avg_entry
                else:
                    pnl_frac = (last_close - float(entry_data["entry_price"])) / float(entry_data["entry_price"])
            else:
                pnl_frac = np.nan

            trades.append({
                **entry_data,
                "exit_date": None,
                "exit_price": np.nan,
                "bars_held_day": bars_held,
                "is_open": True,
                "pnl_pct": float(pnl_frac) if not np.isnan(pnl_frac) else np.nan,
            })

        # ============================================================
        # 6) DataFrame output
        # ============================================================
        pdf_trades = pd.DataFrame(trades, columns=cols + ["entry_idx"])
        if "entry_idx" in pdf_trades.columns:
            pdf_trades = pdf_trades.drop(columns=["entry_idx"])

        # Avoid forcing dtype on array/struct columns. Cast only scalars.
        if not pdf_trades.empty:
            pdf_trades["symbol"] = pdf_trades["symbol"].astype("object")
            pdf_trades["entry_price"] = pd.to_numeric(pdf_trades["entry_price"], errors="coerce")
            pdf_trades["exit_price"] = pd.to_numeric(pdf_trades["exit_price"], errors="coerce")
            pdf_trades["volatility"] = pd.to_numeric(pdf_trades["volatility"], errors="coerce")
            pdf_trades["market_z"] = pd.to_numeric(pdf_trades["market_z"], errors="coerce")
            pdf_trades["is_open"] = pdf_trades["is_open"].fillna(False).astype(bool)
            pdf_trades["pnl_pct"] = pd.to_numeric(pdf_trades["pnl_pct"], errors="coerce")
            pdf_trades["strategy"] = pdf_trades["strategy"].astype("object")

        return pdf_trades

    # ------------------------------------------------------------
    # Schema (explicit name, belongs to THIS class)
    # ------------------------------------------------------------
    day_array_type = ArrayType(DoubleType(), containsNull=True)

    PYRAMID_EVENT_SCHEMA = ArrayType(StructType([
        StructField("day", IntegerType(), False),
        StructField("timestamp", TimestampType(), True),
        StructField("open", DoubleType(), True),
        StructField("close", DoubleType(), True),
        StructField("atr", DoubleType(), True),
        StructField("self_z", DoubleType(), True),
        StructField("market_z", DoubleType(), True),

        StructField("event_type", StringType(), False),     # ENTRY / ADD / SNAPSHOT / EXIT
        StructField("qty_delta", DoubleType(), True),       # add size
        StructField("position_qty", DoubleType(), True),    # total size after event
        StructField("add_count", IntegerType(), True),      # number of ADDs so far
        StructField("avg_entry_after", DoubleType(), True), # weighted avg entry after event
    ]))

    TRADE_SCHEMA_PYRAMID = StructType([
        StructField("symbol", StringType(), False),
        StructField("entry_date", TimestampType(), False),
        StructField("exit_date", TimestampType(), True),
        StructField("entry_price", DoubleType(), False),
        StructField("exit_price", DoubleType(), True),

        StructField("volatility", DoubleType(), True),
        StructField("market_z", DoubleType(), True),
        StructField("mkt_center", DoubleType(), True),
        StructField("mkt_scale", DoubleType(), True),
        StructField("self_z", DoubleType(), True),
        StructField("self_center", DoubleType(), True),
        StructField("self_scale", DoubleType(), True),
        StructField("atr", DoubleType(), True),

        StructField("bars_held_day", IntegerType(), False),
        StructField("is_open", BooleanType(), False),
        StructField("pnl_pct", DoubleType(), True),
        StructField("strategy", StringType(), False),

        # NEW
        StructField("bb_middle_entry", DoubleType(), True),

        StructField("day5_array", day_array_type, True),
        StructField("day10_array", day_array_type, True),
        StructField("day15_array", day_array_type, True),
        StructField("day20_array", day_array_type, True),
        StructField("day30_array", day_array_type, True),
        StructField("day35_array", day_array_type, True),

        StructField("pyramid_events", PYRAMID_EVENT_SCHEMA, True),
    ])

class StrategyB_first_20days:
    """
    Stateless helper for strategy 'b'.
    """
    day_array_type = ArrayType(DoubleType(), containsNull=True)

    def __init__(self, adx_min: float = 20.0):
        self.adx_min = adx_min

    @staticmethod
    def make_day_array(row: pd.Series, day_offset: int):
        import numpy as np

        # helper function that makes sure we get full working day array, even if some values are nan
        def g(k):
            v = row.get(k, np.nan)
            return float(v) if v is not None and v == v else np.nan  # handles None/NaN

        return [
            g("open"), g("close"), g("high"), g("low"),
            g("vol_yearly_median"), g("volatility"), g("H_Volatility30"),
            g("self_z"), g("self_center"), g("self_scale"),
            g("market_z"), g("mkt_center"), g("mkt_scale"),
            g("atr"),
            float(day_offset),
        ]

    def pair_enter_exit(self, pdf_stock_data: pd.DataFrame) -> pd.DataFrame:
        # 1. Ensure Sort and Schema Setup FINAL GAURD to make sure data is ordered by time.
        pdf_stock_data = pdf_stock_data.sort_values("timestamp").reset_index(drop=True)

        cols = [
            "symbol", "entry_date", "exit_date", "entry_price", "exit_price",
            "volatility", "market_z", "mkt_center", "mkt_scale",
            "self_z", "self_center", "self_scale",
            "atr", "bars_held_day",
            "is_open", "pnl_pct", "bb_middle_entry", "strategy",
            "day_array_1", "day_array_2", "day_array_3", "day_array_4", "day_array_5",
            "day_array_6", "day_array_7", "day_array_8", "day_array_9", "day_array_10",
            "day_array_11", "day_array_12", "day_array_13", "day_array_14", "day_array_15",
            "day_array_16", "day_array_17", "day_array_18", "day_array_19", "day_array_20",
        ]

        if pdf_stock_data.empty:
            return pd.DataFrame(columns=cols)

        # 2. Internal Signal Generation (Bridges the Gap and Prevents KeyErrors)
        pdf_stock_data['buy_signal'] = (
                (pdf_stock_data['MACD'] > pdf_stock_data['signal']) &
                (pdf_stock_data['MACD'].shift(1) <= pdf_stock_data['signal'].shift(1)) &
                (pdf_stock_data['adx'] >= 20.0) &
                (pdf_stock_data['chikou_span'] > pdf_stock_data['close'].shift(26))
        )

        pdf_stock_data['exit_signal'] = (
                (pdf_stock_data['close'].shift(1) > pdf_stock_data['bb_middle'].shift(1)) &
                (pdf_stock_data['close'] < pdf_stock_data['bb_middle'])
        )

        # 3. Initialize Tracking Variables
        symbol = pdf_stock_data["symbol"].iloc[0]
        in_position = False
        entry_data = {}
        trades = []
        entry_bar = None
        trade_bar_tracker = 0

        # 4. Sequential Matching Loop
        for i in range(len(pdf_stock_data)):
            row = pdf_stock_data.iloc[i]

            if in_position and not pd.isna(row['close']):
                trade_bar_tracker += 1

            # ENTRY LOGIC
            if row['buy_signal'] and not in_position and not pd.isna(row['close']):

                trade_bar_tracker = 0

                entry_data = {
                    "symbol": symbol,
                    "entry_date": row['timestamp'],
                    "entry_idx": i,
                    "entry_price": row['close'],
                    "volatility": row.get('vol_yearly_median', np.nan),
                    # Capture Context at moment of entry
                    "market_z": row.get('market_z', np.nan),
                    "mkt_center": row.get('mkt_center', np.nan),
                    "mkt_scale": row.get('mkt_scale', np.nan),
                    "self_z": row.get('self_z', np.nan),
                    "self_center": row.get('self_center', np.nan),
                    "self_scale": row.get('self_scale', np.nan),
                    "atr": row.get('atr', np.nan),

                    "bb_middle_entry": row.get("bb_middle", np.nan),

                    "strategy": "StrategyB_first_20days",

                    # initialize day arrays (must be INSIDE the dict)
                    **{f"day_array_{k}": None for k in range(1, 21)},
                }
                in_position = True
                entry_bar = i

            # EXIT LOGIC
            elif row['exit_signal'] and in_position and not pd.isna(row['close']):
                trades.append({
                    **entry_data,
                    "exit_date": row['timestamp'],
                    "exit_price": row['close'],
                    "bars_held_day": i - entry_bar,
                    "is_open": False,
                    "pnl_pct": (row['close'] - entry_data['entry_price']) / entry_data['entry_price']
                })

                # Reset tracker vars
                in_position = False
                entry_bar = None
                trade_bar_tracker = 0

            # TRACK FIRST 20 DAYS
            elif in_position and 1<=trade_bar_tracker<=20 and not pd.isna(row['close']):

                day_array = self.make_day_array(row, trade_bar_tracker)

                entry_data[f"day_array_{trade_bar_tracker}"] = day_array


        # 5. Handle Final Open Trade
        if in_position:
            last_row = pdf_stock_data.iloc[-1]
            trades.append({
                **entry_data,
                "exit_date": None,
                "exit_price": np.nan,
                "bars_held_day": i - entry_bar,
                "is_open": True,
                "pnl_pct": (last_row['close'] - entry_data['entry_price']) / entry_data['entry_price']
            })

        # 6. Cleanup DataFrame and Type Casting
        pdf_trades = pd.DataFrame(trades, columns=cols)

        # Remove entry_idx helper before returning
        if "entry_idx" in pdf_trades.columns:
            pdf_trades = pdf_trades.drop(columns=["entry_idx"])

        return pdf_trades.astype({
            "symbol": "object", "entry_price": "float64", "exit_price": "float64",
            "volatility": "float64", "market_z": "float64", "is_open": "bool",
            "pnl_pct": "float64", "bb_middle_entry" : "float64" , "strategy": "object"
        })
    TRADE_SCHEMA_FIRST_20DAYS = StructType([
        StructField("symbol", StringType(), False),
        StructField("strategy", StringType(), False),
        StructField("entry_date", TimestampType(), False),
        StructField("exit_date", TimestampType(), True),
        StructField("entry_price", DoubleType(), False),
        StructField("exit_price", DoubleType(), True),
        StructField("volatility", DoubleType(), True),
        StructField("market_z", DoubleType(), True),
        StructField("mkt_center", DoubleType(), True),
        StructField("mkt_scale", DoubleType(), True),
        StructField("self_z", DoubleType(), True),
        StructField("self_center", DoubleType(), True),
        StructField("self_scale", DoubleType(), True),
        StructField("atr", DoubleType(), True),
        StructField("bars_held_day", IntegerType(), False),
        StructField("is_open", BooleanType(), False),
        StructField("pnl_pct", DoubleType(), True),
        StructField("bb_middle_entry", DoubleType(), True),


        StructField("day_array_1", day_array_type, True),
        StructField("day_array_2", day_array_type, True),
        StructField("day_array_3", day_array_type, True),
        StructField("day_array_4", day_array_type, True),
        StructField("day_array_5", day_array_type, True),
        StructField("day_array_6", day_array_type, True),
        StructField("day_array_7", day_array_type, True),
        StructField("day_array_8", day_array_type, True),
        StructField("day_array_9", day_array_type, True),
        StructField("day_array_10", day_array_type, True),
        StructField("day_array_11", day_array_type, True),
        StructField("day_array_12", day_array_type, True),
        StructField("day_array_13", day_array_type, True),
        StructField("day_array_14", day_array_type, True),
        StructField("day_array_15", day_array_type, True),
        StructField("day_array_16", day_array_type, True),
        StructField("day_array_17", day_array_type, True),
        StructField("day_array_18", day_array_type, True),
        StructField("day_array_19", day_array_type, True),
        StructField("day_array_20", day_array_type, True),
    ])

class PyramidSchedule:
    """
    Defines WHEN we add and HOW MUCH we add.

    We keep this separate so:
      - you can swap schedules without touching strategy logic,
      - you can later optimize schedule parameters easily.

    Baseline schedule (your current plan):
      day 0  : +10
      day 5  : +20
      day 10 : +30
      day 20 : +30
      day 35 : +10
      total  : 100
    """
    def __init__(self, steps=None):
        self.steps = steps or [(0, 10.0), (5, 20.0), (10, 30.0), (20, 30.0), (35, 10.0)]
        # Ensure sorted by day offset
        self.steps = sorted(self.steps, key=lambda x: x[0])

    @property
    def days(self):
        return [d for d, _ in self.steps]

    def qty_for_day(self, day_offset: int) -> float:
        """Return qty_delta scheduled exactly at this day_offset, else 0."""
        for d, q in self.steps:
            if d == day_offset:
                return float(q)
        return 0.0


class PyramidEventBuilder:
    """
    Builds one event dict that matches Spark array<struct> schema.

    Event schema goal:
      - easy to explode() in Spark
      - enough info to reconstruct:
          * how many adds happened
          * position size over time
          * avg entry over time
          * context at each add/snapshot
    """
    @staticmethod
    def make_event(*, day: int, row, event_type: str,
                   qty_delta: float,
                   position_qty: float,
                   add_count: int,
                   avg_entry_after: float | None) -> dict:
        ts = pd.to_datetime(row.get("timestamp"), errors="coerce")
        if pd.isna(ts):
            ts = None
        else:
            ts = ts.to_pydatetime()

        def f(x):
            try:
                if x is None or (isinstance(x, float) and np.isnan(x)):
                    return None
                return float(x)
            except Exception:
                return None

        return {
            "day": int(day),
            "timestamp": ts,
            "open": f(row.get("open")),
            "close": f(row.get("close")),
            "atr": f(row.get("atr")),
            "self_z": f(row.get("self_z")),
            "market_z": f(row.get("market_z")),

            # NEW FIELDS
            "event_type": str(event_type),              # ENTRY / ADD / SNAPSHOT / EXIT
            "qty_delta": f(qty_delta),                  # how much we changed size at this event
            "position_qty": f(position_qty),            # size AFTER event
            "add_count": int(add_count),                # number of ADDs executed so far
            "avg_entry_after": f(avg_entry_after),      # weighted avg entry AFTER event
        }
