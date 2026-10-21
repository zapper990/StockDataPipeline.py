

class StrategyB_first_20days:
    """
    Stateless helper for strategy 'b'.
    """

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
