import os
from typing import Iterable, List, Sequence
from datetime import date

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment
from alpaca.trading.client import TradingClient

from pyspark.sql import Row, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, TimestampType,
    DoubleType, LongType
)

class download_alpaca:
    def __init__(self):
        self.key = os.getenv("ALPACA_API_KEY")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY")
        if not (self.key and self.secret_key):
            raise EnvironmentError("Set ALPACA_API_KEY / ALPACA_SECRET_KEY in .env next to docker-compose.yml, then: docker compose up -d --force-recreate")
        self.client = StockHistoricalDataClient(api_key=self.key, secret_key=self.secret_key)
        self.trading_client = TradingClient(api_key=self.key, secret_key=self.secret_key, paper = True)



    #----------Main Function for the class----------------------
    def market_open(self) -> bool:
        """
        Return True if the US stock market is currently open, False otherwise.
        """
        clock = self.trading_client.get_clock()
        return clock.is_open

    def latest_day_bar_date(self, tickers) -> date | None:
        """
        Given a list of tickers, fetch the latest daily bar for each
        and return the maximum date found (or None if no bars).
        """
        if not tickers:
            return None

        request_params = StockBarsRequest(
            symbol_or_symbols=tickers,
            timeframe=TimeFrame.Day,
            limit=1,
        )
        barset = self.client.get_stock_bars(request_params)

        # BarSet -> use .data (dict: symbol -> list[Bar])
        data = getattr(barset, "data", {}) or {}

        latest_date: date | None = None

        for symbol, bar_list in data.items():
            if not bar_list:
                continue
            bar = bar_list[0]          # limit=1, so first is the latest
            bar_date = bar.timestamp.date()
            if latest_date is None or bar_date > latest_date:
                latest_date = bar_date

        return latest_date

    def alpaca_group_download_spark(
            self,
            spark,
            tickers,
            start,
            end,
            batch_size=90,
            auto_adjust=True,
            timeframe=TimeFrame.Day
    ):
        adjustment = Adjustment.ALL if auto_adjust else Adjustment.RAW
        schema = self._bars_schema()
        batch_dfs = []

        # Prepare batches
        batches = list(self._batches(tickers, batch_size))
        total_batches = len(batches)

        print(f"[Alpaca] Starting download: {len(tickers)} tickers "
              f"in {total_batches} batches | {start} → {end}")

        for i, batch in enumerate(batches):
            print(f"[Alpaca] Batch {i + 1}/{total_batches} | "
                  f"{len(batch)} tickers...")

            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=timeframe,
                start=start,
                end=end,
                adjustment=adjustment,
            )

            rows = self._fetch_all_pages(self.client, req)

            if not rows:
                print(f"[Alpaca] Batch {i + 1} returned 0 rows.")
                continue

            df_batch = spark.createDataFrame(rows, schema=schema)
            df_batch = df_batch.withColumn("timestamp", F.to_timestamp("timestamp"))
            batch_dfs.append(df_batch)

            print(f"[Alpaca] Batch {i + 1}/{total_batches} complete: "
                  f"{df_batch.count()} rows.")

        if not batch_dfs:
            print("[Alpaca] No data returned for entire download.")
            return spark.createDataFrame(spark.sparkContext.emptyRDD(), schema)

        print(f"[Alpaca] Unioning all {total_batches} batch DataFrames...")
        out = self._union_all_dfs(batch_dfs)

        out = out.dropna(subset=["timestamp"])
        out = out.orderBy("symbol", "timestamp")

        print(f"[Alpaca] Download complete. Total rows: {out.count()}")
        return out

    #--------------Helper functions------------------
    @staticmethod
    def _batches(seq: Iterable, n: int):
        seq = list(seq)
        for i in range(0, len(seq), n):
            yield seq[i:i + n]

    @staticmethod
    def _bars_schema():
        return StructType([
            StructField("symbol", StringType(), False),
            StructField("timestamp", TimestampType(), False),
            StructField("open", DoubleType(), True),
            StructField("high", DoubleType(), True),
            StructField("low", DoubleType(), True),
            StructField("close", DoubleType(), True),
            StructField("volume", LongType(), True),
            StructField("vwap", DoubleType(), True),
            StructField("trade_count", LongType(), True),
        ])

    @staticmethod
    def _resp_to_rows(resp):
        rows = []
        data = getattr(resp, "data", {}) or {}
        for sym, bars in data.items():
            for b in bars:
                rows.append(Row(
                    symbol=sym,
                    timestamp=getattr(b, "timestamp", None),
                    open=float(b.open) if getattr(b, "open", None) is not None else None,
                    high=float(b.high) if getattr(b, "high", None) is not None else None,
                    low=float(b.low) if getattr(b, "low", None) is not None else None,
                    close=float(b.close) if getattr(b, "close", None) is not None else None,
                    volume=int(b.volume) if getattr(b, "volume", None) is not None else None,
                    vwap=float(b.vwap) if getattr(b, "vwap", None) is not None else None,
                    trade_count=int(b.trade_count) if getattr(b, "trade_count", None) is not None else None,
                ))
        return rows

    @staticmethod
    def _fetch_all_pages(client, req):
        rows = []
        page_token = None
        while True:
            if page_token:
                req.page_token = page_token
            resp = client.get_stock_bars(req)
            rows.extend(download_alpaca._resp_to_rows(resp))
            page_token = getattr(resp, "next_page_token", None)
            if not page_token:
                break
        return rows

    @staticmethod
    def _union_all_dfs(dfs):
        if not dfs:
            raise ValueError("No DataFrames to union")
        combined = dfs[0]
        for next_df in dfs[1:]:
            combined = combined.unionByName(next_df, allowMissingColumns=True)
        return combined
    
    