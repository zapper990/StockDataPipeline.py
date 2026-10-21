import asyncio
import json
import os
import threading
from collections import deque

import pandas as pd
import plotly.graph_objects as go
import websockets
from dash import Dash, dcc, html
from dash import Input, Output, ctx
from dash import dash_table
from dash import no_update
from pyspark.sql import functions as F
import datetime

from s3_store import S3ParquetStore  # your existing store class

HIST_CACHE = {}  # (symbol, timeframe_label) -> pandas.DataFrame


# =====================================================================
# 1) Historic data loader for UI (S3 -> Spark -> Pandas)
# =====================================================================

class S3HistoricStore_UI:
    """
    Reads historical OHLCV data for the UI charts directly from S3 parquet,
    using the SAME format written by S3ParquetStore.
    """

    def __init__(self, spark):
        self.spark = spark
        self.store = S3ParquetStore(spark)  # uses your default paths

    def load_history(self, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
        """
        timeframe = 'minute', 'hour', 'day'
        Returns a Pandas dataframe ready for Plotly/Dash.

        Columns: timestamp, open, high, low, close, volume
        """
        hist_path = self.store.historic  # e.g. s3a://alpacadsc/historic1/

        # Load only this symbol and recent window
        sdf = (
            self.spark.read.parquet(hist_path)
            .filter(F.col("symbol") == symbol)
            .filter(
                F.col("timestamp") >= F.current_timestamp() - F.expr(f"INTERVAL {days} DAYS")
            )
            .orderBy("timestamp")
        )

        pdf = sdf.toPandas()
        if pdf.empty:
            return pdf

        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])

        # Resample depending on timeframe
        if timeframe == "day":
            rule = "1D"
        elif timeframe == "hour":
            rule = "1H"
        else:
            rule = "1T"  # minute

        pdf = (
            pdf.set_index("timestamp")
            .resample(rule)
            .agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            })
            .dropna(subset=["open"])
            .reset_index()
        )

        return pdf


# =====================================================================
# 2) StreamManager – live Alpaca websocket + accessors for UI
# =====================================================================

class StreamManager:
    """
    Manages:
      - Historic data (via S3HistoricStore_UI)
      - Live bar/trade streaming from Alpaca via websocket

    UI will:
      - call get_historical_bars(...) for S3 data
      - call get_live_trades_df(...) for live overlay
    """

    def __init__(
        self,
        tickers,
        historic_store: S3HistoricStore_UI,
        feed: str = "iex",
        key: str | None = None,
        secret: str | None = None,
    ):
        self.tickers = list(tickers)
        self.feed = feed
        self.historic_store = historic_store

        # Live buffers
        self.bars_buffer = {sym: deque(maxlen=500) for sym in self.tickers}
        self.trades_buffer = {sym: deque(maxlen=5000) for sym in self.tickers}

        # ------------------------------------------------------------------
        # Alpaca credentials
        # 1) Prefer explicit args (key=..., secret=...)
        # 2) Then environment variables (APCA_KEY_ID, APCA_SECRET_KEY)
        # 3) Finally fall back to hard-coded defaults (Option B)
        # ------------------------------------------------------------------
        DEFAULT_KEY = "PKD24V2E7CW6MNCLB52H7LT77C"
        DEFAULT_SECRET = "HfeDfGf2kLaMr95KU1E9jTuLSGxjmS4uodeFJ51xq3HA"

        self.key = key or os.getenv("APCA_KEY_ID") or DEFAULT_KEY
        self.secret = secret or os.getenv("APCA_SECRET_KEY") or DEFAULT_SECRET

        if not self.key or not self.secret:
            # This basically should never happen with defaults in place,
            # but keep the check to avoid a confusing websocket failure.
            raise RuntimeError(
                "Alpaca creds missing. Set key/secret args, "
                "APCA_KEY_ID/APCA_SECRET_KEY env vars, or DEFAULT_KEY/DEFAULT_SECRET."
            )

        self.url = f"wss://stream.data.alpaca.markets/v2/{self.feed}"

    # ---------- public API for UI ----------

    def get_historical_bars(self, symbol: str, timeframe: str, lookback_days: int) -> pd.DataFrame:
        return self.historic_store.load_history(symbol, timeframe, lookback_days)

    def get_live_trades_df(self, symbol: str, max_points: int = 1000) -> pd.DataFrame:
        """
        Return recent trades for a symbol from the in-memory deque as a Pandas DF.
        """
        dq = self.trades_buffer.get(symbol)
        if not dq:
            return pd.DataFrame(columns=["timestamp", "price", "size"])

        data = list(dq)
        if not data:
            return pd.DataFrame(columns=["timestamp", "price", "size"])

        df = pd.DataFrame(data)
        if len(df) > max_points:
            df = df.iloc[-max_points:]

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
        return df

    # ---------- websocket internals ----------

    @staticmethod
    def _parse_bar(item: dict) -> dict:
        return {
            "symbol": item.get("S"),
            "timestamp": item.get("t"),
            "open": item.get("o"),
            "high": item.get("h"),
            "low": item.get("l"),
            "close": item.get("c"),
            "volume": item.get("v"),
        }

    @staticmethod
    def _parse_trade(item: dict) -> dict:
        return {
            "symbol": item.get("S"),
            "timestamp": item.get("t"),
            "price": item.get("p"),
            "size": item.get("s"),
        }

    async def _stream_loop(self):
        """
        Long-lived loop:
          - connects to Alpaca websocket
          - authenticates
          - subscribes to trades & bars
          - fills self.bars_buffer / self.trades_buffer
        """
        symbols = self.tickers

        while True:
            try:
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20) as ws:
                    print("[Stream] Connected, waiting for welcome...")
                    print(await ws.recv())  # welcome

                    # Auth
                    await ws.send(json.dumps({
                        "action": "auth",
                        "key": self.key,
                        "secret": self.secret
                    }))
                    print("[Stream] Auth response:", await ws.recv())

                    # Subscribe
                    await ws.send(json.dumps({
                        "action": "subscribe",
                        "trades": symbols,
                        "bars": symbols,
                    }))
                    print("[Stream] Subscription:", await ws.recv())

                    # Main receive loop
                    async for msg in ws:
                        data = json.loads(msg)
                        for item in data:
                            T = item.get("T")
                            sym = item.get("S")

                            if sym not in self.tickers:
                                continue

                            if T == "b":  # bar
                                bar = self._parse_bar(item)
                                self.bars_buffer[sym].append(bar)

                            elif T == "t":  # trade
                                trade = self._parse_trade(item)
                                self.trades_buffer[sym].append(trade)

                            elif T == "error":
                                print("[Stream] Error item:", item)

            except Exception as e:
                print("[Stream] Crashed, reconnecting in 3s:", e)
                await asyncio.sleep(3)

    def start_background(self):
        """
        Starts the websocket stream in a background thread.
        You just call this once before running Dash.
        """

        def runner():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._stream_loop())

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        print("[Stream] Background thread started.")

# =====================================================================
# 3) Dash UI class
# =====================================================================

class StockDashboardUI:
    def __init__(self, stream_manager: StreamManager):
        self.sm = stream_manager
        self.app = Dash(__name__)
        self._build_layout()
        self._register_callbacks()

    def _build_layout(self):
        tickers = self.sm.tickers

        self.app.layout = html.Div([
            html.H2("Stock Project – Live + Historical Viewer"),

            # ============================
            # SYMBOL + TIMEFRAME ROW
            # ============================
            html.Div([
                dcc.Dropdown(
                    id="symbol-dropdown",
                    options=[{"label": s, "value": s} for s in tickers],
                    value=tickers[0],
                    clearable=False,
                    style={"width": "200px", "display": "inline-block", "margin-right": "10px"},
                ),
                dcc.Dropdown(
                    id="timeframe-dropdown",
                    options=[
                        {"label": "Daily", "value": "day"},
                        {"label": "Hourly", "value": "hour"},
                        {"label": "Minute", "value": "minute"},
                    ],
                    value="day",
                    clearable=False,
                    style={"width": "200px", "display": "inline-block"},
                ),
            ], style={"margin-bottom": "10px"}),

            # ============================
            # DATE SEARCH INPUT + TABLE
            # ============================
            html.Div([
                html.H4("Search Trades by Date"),
                dcc.Input(
                    id="trade-date-input",
                    type="text",
                    placeholder="YYYY-MM-DD",
                    style={"width": "200px", "margin-right": "10px"}
                ),
                html.Button("Search", id="search-trades-button"),

                html.Div(id="trade-search-status", style={"margin-top": "10px"}),

                dash_table.DataTable(
                    id="trade-table",
                    columns=[
                        {"name": "Symbol", "id": "symbol"},
                        {"name": "Enter Time", "id": "enter_time"},
                        {"name": "Exit Time", "id": "exit_time"},
                        {"name": "Profit", "id": "profit"},
                    ],
                    data=[],
                    row_selectable="single",
                    style_table={"height": "300px", "overflowY": "auto"},
                    style_cell={"textAlign": "left"},
                )
            ], style={
                "border": "1px solid #ccc",
                "padding": "10px",
                "margin-bottom": "20px"
            }),

            html.Div(id="status-text", style={"margin-bottom": "10px"}),

            dcc.Graph(id="candlestick"),

            dcc.Interval(id="interval", interval=2000, n_intervals=0),
        ])

    def _register_callbacks(self):
        app = self.app
        sm = self.sm

        @app.callback(
            [Output("candlestick", "figure"),
             Output("status-text", "children")],
            [Input("interval", "n_intervals"),
             Input("symbol-dropdown", "value"),
             Input("timeframe-dropdown", "value")]
        )
        def update_figure(n_intervals, symbol, timeframe_label):
            # Decide how far back to look by timeframe
            if timeframe_label == "day":
                lookback_days = 120
            elif timeframe_label == "hour":
                lookback_days = 10
            else:
                lookback_days = 3

            cache_key = (symbol, timeframe_label)
            trigger = ctx.triggered_id

            # ------------------------------------------------------------------
            # 1) Historical from S3:
            #    Only reload when symbol or timeframe changed, or cache is empty.
            #    For the interval ticks we re-use cached data.
            # ------------------------------------------------------------------
            global HIST_CACHE

            if trigger in ("symbol-dropdown", "timeframe-dropdown") or cache_key not in HIST_CACHE:
                hist_df = sm.get_historical_bars(symbol, timeframe_label, lookback_days)
                HIST_CACHE[cache_key] = hist_df
            else:
                hist_df = HIST_CACHE.get(cache_key, pd.DataFrame())

            fig = go.Figure()

            if not hist_df.empty:
                fig.add_trace(go.Candlestick(
                    x=hist_df["timestamp"],
                    open=hist_df["open"],
                    high=hist_df["high"],
                    low=hist_df["low"],
                    close=hist_df["close"],
                    name=f"{symbol} historical",
                ))
            else:
                fig.update_layout(title=f"{symbol}: no historical data from S3 yet")

            # ------------------------------------------------------------------
            # 2) Live trades overlay – still updated every interval tick
            # ------------------------------------------------------------------
            if timeframe_label in ("minute", "hour"):
                live_df = sm.get_live_trades_df(symbol)
                if not live_df.empty:
                    fig.add_trace(go.Scatter(
                        x=live_df["timestamp"],
                        y=live_df["price"],
                        mode="lines",
                        name=f"{symbol} live trades",
                    ))

            pretty_tf = {"day": "Daily", "hour": "Hourly", "minute": "Minute"}[timeframe_label]
            fig.update_layout(
                title=f"{symbol} – {pretty_tf} (S3 history + live overlay)",
                xaxis_title="Time",
                yaxis_title="Price",
                xaxis_rangeslider_visible=False,
                uirevision=f"{symbol}-{timeframe_label}",
            )

            status = (
                f"Symbol: {symbol} | Timeframe: {pretty_tf} | "
                f"Refresh #{n_intervals} | "
                f"Live trades buffered: {len(sm.trades_buffer.get(symbol, []))}"
            )

            return fig, status

        # ------------------------------
        #  TRADE SEARCH CALLBACK
        # ------------------------------
        @app.callback(
            Output("trade-table", "data"),
            Output("trade-search-status", "children"),
            Input("search-trades-button", "n_clicks"),
            Input("trade-date-input", "value"),
            prevent_initial_call=True
        )
        def search_trades(n_clicks, date_str):
            if not date_str:
                return [], "Enter a date."

            try:
                day = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
            except Exception:
                return [], "Invalid date format. Use YYYY-MM-DD."

            # Load trades from S3
            sdf = sm.historic_store.spark.read.parquet(
                sm.historic_store.store.trades
            ).filter(
                (F.to_date("enter_time") == F.lit(day))
            )

            pdf = sdf.toPandas()
            if pdf.empty:
                return [], f"No trades on {date_str}."

            table_rows = pdf[["symbol", "enter_time", "exit_time", "profit"]].to_dict("records")
            return table_rows, f"Found {len(table_rows)} trades on {date_str}."

        # ------------------------------
        #  TABLE ROW SELECT -> UPDATE SYMBOL
        # ------------------------------
        @app.callback(
            Output("symbol-dropdown", "value"),
            Input("trade-table", "selected_rows"),
            Input("trade-table", "data"),
            prevent_initial_call=True
        )
        def select_symbol(selected_rows, data):
            if not selected_rows or not data:
                return no_update

            row = data[selected_rows[0]]
            return row["symbol"]

    def run(self, debug=False):
        # use_reloader=False is important so Spark code isn't executed twice
        self.app.run(
            debug=debug,
            host="0.0.0.0",
            port=8050,
            use_reloader=False
        )