import os
import pandas as pd
from datetime import datetime, date, timedelta

from download_alpaca import download_alpaca
from s3_store import S3ParquetStore
import re


class build_core_data:
    """
    Build and maintain core Russell data in S3.

    - On first run (no data in S3): bootstrap all Russell years from the Excel.
    - On later runs: only append missing days for the latest Russell year
      using update_data (full-day bars only).
    """

    def __init__(self, spark, file_name="Test Russel List.xlsx"):
        self.spark = spark
        self.file_name = file_name
        self.downloader = download_alpaca()

    # ======================================================================
    # Public entry point
    # ======================================================================
    def build_core(self):
        store = S3ParquetStore(self.spark)
        core_path = store.historic or store.temp_master

        russell_lists = self.load_ticker_lists_with_title()

        # Identify the final Russell year column
        last_index = len(russell_lists) - 1

        needs_bootstrap = False

        for idx, row in enumerate(russell_lists):
            header = row[0]

            # LAST RUSSELL YEAR uses special rule:
            is_last = (idx == last_index)

            if not self.russell_year_has_data(store, core_path, header, is_last_russell_year=is_last):
                needs_bootstrap = True
                break  # if one needs bootstrap, we must do bootstrap

        if not needs_bootstrap:
            print("All Russell year partitions accounted for. Running incremental update only…")
            self.update_data(self.spark)
            return

        print("Data missing for one or more Russell years. Running FULL or PARTIAL bootstrap…")
        self._bootstrap_all_years(store, core_path)

        # After bootstrap, finish with incremental update
        self.update_data(self.spark)

    # ======================================================================
    # Bootstrap logic (replaces the old column_step + unionByName approach)
    # ======================================================================
    def _bootstrap_all_years(self, store: S3ParquetStore, core_path: str):
        """
        For each Russell year in the Excel, download the full period
        (clamped to today/yesterday rules) and write directly to S3
        using partitioned append.
        
        Essentially the old build_core function but cleaned up a allitle,
        and not being run dirrectly. Instead it goes throught a checker.
        If core already exits, checkers gives responsibility to update_data,
        if core data does not exits this rebuilds it all over again.
        """
        list_Russel = self.load_ticker_lists_with_title()

        for row in list_Russel:
            header = row[0]       # e.g. "2020-2021"
            tickers = row[1:]     # list of tickers in that Russell year

            start, end = self.header_to_date(header)

            # If header_to_date decided this is entirely in the future, skip it.
            if start is None or end is None:
                print(f"Skipping {header}: period is entirely in the future. Consider removing that column.")
                continue

            print(
                f"================ Downloading {len(tickers)} tickers for Russell period {header}: "
                f"{start} to {end} ================"
            )

            sdf_year = self.downloader.alpaca_group_download_spark(
                spark=self.spark,
                tickers=tickers,
                start=start,
                end=end,
                batch_size=200,
                auto_adjust=True,
            )

            # Write directly to S3 in append mode, partitioned by year/symbol/date
            store.storeHistoricA(sdf_year, path=core_path)

        print("___________________________ Core Bootstrap Complete ___________________________")

    # ======================================================================
    # Check if a year has a Paraquet File in S3
    # ======================================================================

    def russell_year_has_data(
            self,
            store: S3ParquetStore,
            core_path: str,
            header: str,
            is_last_russell_year: bool = False
    ) -> bool:
        """
        Determine if a Russell year has data.

        If NOT last Russell year:
            - Require BOTH calendar years.

        If IS last Russell year:
            - Only require FIRST calendar year.
        """
        # year interval  russel year take place in
        y_start, y_end = self.parse_russell_header(header)

        # Check S3 partitions for existence
        has_start_year = store.year_partition_has_data(core_path, y_start)
        has_end_year = store.year_partition_has_data(core_path, y_end)

        if is_last_russell_year:
            if has_start_year:
                print(f"[Russell {header}] LAST YEAR → First year {y_start} exists → OK")
                return True
            else:
                print(f"[Russell {header}] LAST YEAR → Missing {y_start} → NEED REBUILD")
                return False

        # Normal rule: require both years
        if has_start_year and has_end_year:
            print(f"[Russell {header}] Both years ({y_start},{y_end}) present → OK")
            return True
        else:
            print(f"[Russell {header}] Missing:",
                  f"{y_start if not has_start_year else ''}",
                  f"{y_end if not has_end_year else ''}")
            return False

    @staticmethod
    def parse_russell_header(header: str):
        parts = header.split("-")

        if len(parts) != 2:
            raise ValueError(f"Invalid Russell header format: {header}")

        try:
            y_start = int(parts[0])
            y_end = int(parts[1])
        except ValueError:
            raise ValueError(f"Header contains non-integer years: {header}")

        if y_end != y_start + 1:
            print(f"Warning: Russell header {header} does not span consecutive years.")

        return y_start, y_end

    # ======================================================================
    # Support Functions
    # ======================================================================
    def load_ticker_lists_with_title(self):
        """
        Read Excel with one column per Russell year, where:
        - col header: "YYYY-YYYY"
        - values: tickers in that Russell period
        Returns: list of rows: [header, t1, t2, ...]
        """
        path = os.path.join("data", self.file_name)
        df = pd.read_excel(path)

        out = []
        for col in df.columns:
            tickers = df[col].dropna().astype(str).tolist()
            out.append([col] + tickers)   # [header, tickers...]
        return out

    @staticmethod
    def header_to_date(item):
        """
        Convert a Russell header like '2024-2025' into a date range:
        [YYYY-07-01, nextYYYY-06-30], clamped to yesterday / no future.

        Returns: (start_iso_str, end_iso_str) or (None, None) if the whole
        period is in the future.
        """
        start, end = item.split("-")
        start = start + "-07-01"
        end = end + "-06-30"

        # Convert to date objects
        start_date = datetime.strptime(start, "%Y-%m-%d").date()
        end_date   = datetime.strptime(end, "%Y-%m-%d").date()

        today = date.today()

        # If the whole period is in the future, skip
        if start_date >= today:
            return None, None

        # If end is today or beyond, clamp to yesterday
        if end_date >= today:
            end_date = today - timedelta(days=1)

        return start_date.isoformat(), end_date.isoformat()

    # ======================================================================
    # Your existing incremental update logic (mostly unchanged)
    # ======================================================================
    def update_data(self, spark):
        """
        Incrementally update core data in S3:
        - Check existing min/max timestamp in S3
        - Compare to latest bar date from Alpaca for the latest Russell list
        - If behind, download only missing days and append to S3

        This focuses on the *latest* Russell column in the Excel.
        """

        # ---------- 1) Initialize helpers ----------
        store = S3ParquetStore(spark)
        core_builder = build_core_data(spark, file_name=self.file_name)
        downloader = download_alpaca()

        # Where your core data actually lives
        core_path = store.historic or store.temp_master

        # ---------- 2) Get current date coverage from S3 ----------
        try:
            min_ts, max_ts = store.min_max_dates(path=core_path)
        except Exception as e:
            print(f"Could not read existing core data from {core_path}. Error: {e}")
            return

        max_date = max_ts.date()
        today = date.today()

        print(f"Current S3 core range: {min_ts} to {max_ts} (max_date={max_date}, today={today})")

        # If we are already up to today or beyond, nothing to do
        if max_date >= today:
            print("Core data already up to date. No update needed.")
            return

        # ---------- 3) Get latest Russell list (most recent column in Excel) ----------
        full_tickers = core_builder.load_ticker_lists_with_title()
        latest_year_row = full_tickers[-1]  # last column: [header, t1, t2, ...]
        latest_header = latest_year_row[0]
        latest_russell_list = latest_year_row[1:]

        print(f"Latest Russell set: {latest_header}, tickers={len(latest_russell_list)}")

        if not latest_russell_list:
            print("No tickers found in latest Russell list. Aborting update.")
            return

        # ---------- 3.5) Get current Russell period start date ----------
        russell_start_str, russell_end_str = self.header_to_date(latest_header)

        # If even the start is None, this period is entirely in the future → nothing to do
        if russell_start_str is None:
            print(f"Latest Russell period {latest_header} is entirely in the future. No update needed.")
            return

        russell_start_date = datetime.strptime(russell_start_str, "%Y-%m-%d").date()

        # ---------- 4) Ask Alpaca what the latest daily bar date is ----------
        latest_api_date = downloader.latest_day_bar_date(latest_russell_list)
        if isinstance(latest_api_date, datetime):
            latest_api_date = latest_api_date.date()

        if latest_api_date is None:
            print("Alpaca returned no bars for the latest Russell list. Aborting update.")
            return

        print(f"Latest daily bar date at Alpaca: {latest_api_date}")

        # If Alpaca doesn't have anything beyond what we already have, no need to update
        if latest_api_date <= max_date:
            print("No newer data at Alpaca than already in S3. No update needed.")
            return

        # ---------- 5) Decide start and end dates ----------
        market_is_open = downloader.market_open()
        print(f"Market open? {market_is_open}")

        candidate_start = max_date + timedelta(days=1)
        start_date = max(candidate_start, russell_start_date)

        end_candidate = latest_api_date

        today = date.today()
        if market_is_open and end_candidate >= today:
            end_date = today - timedelta(days=1)
            print("Market is open; capping end date to yesterday.")
        else:
            end_date = min(end_candidate, today)
            print("Market is closed or end_candidate < today; using latest API date.")

        if start_date > end_date:
            print(f"No full new days to download. start_date={start_date}, end_date={end_date}")
            return

        print(f"Downloading new data from {start_date} to {end_date} for {len(latest_russell_list)} tickers.")

        # ---------- 6) Download missing chunk ----------
        new_df = downloader.alpaca_group_download_spark(
            spark=spark,
            tickers=latest_russell_list,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            batch_size=200,
            auto_adjust=True,
        )

        print("New rows downloaded:", new_df.count())

        # ---------- 7) Append to S3 core store (partitioned) ----------
        store.storeHistoricA(new_df, path=core_path)
        print("New data appended to core store.")

    # Need method/class for updating stored data to present
    # Need method/class to download hourly/min data for trades
    # Stream data for select ticker

        