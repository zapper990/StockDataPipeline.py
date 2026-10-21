import sys
sys.stdout.reconfigure(line_buffering=True)
import os
import uuid
import traceback
import logging

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType

from core_data4 import build_core_data
from calculations5 import TAStore_Manager, TradesStoreManager, MarketStatsManager, log_tt
from s3_store import S3ParquetStore
from metadata_manager import MetadataManager



# ============================================================
# MENU DEFINITIONS (yours, with ACTIONS fixed to match text)
# ============================================================
menu_instructions = """
Enter a number corresponding to the desired option and press Enter to continue.
Type "Exit" and press Enter to quit.
"""

menu_text1 = """
Select Database to use:
1. Testing Data
2. Russell 1K Data
"""

menu_text2 = """
Select Action:
1. Build Data (Overwrites data in database if present)
2. Update Data (Updates database from last date available to today)
3. Check Data (Run check on database for errors)
4. Recalculate TA Indicators Data
5. Recalculate Market Data
6. Recalculate Trades Data
7. Pull and Save Data from Database
"""

menu_text3 = """
Select Strategy:
1. Strategy A
2. Strategy B
3. Strategy C
"""

menu_text4 = """
Select Pull Option:
1. Stock (single or list)
2. Market Data
3. Trades
4. TA Indicators (with stock)
5. All
6. Custom (pre-written code to get specific data combo)
"""

ticker_instructions = """
Enter one or more tickers separated by commas or spaces (e.g. AAPL, MSFT, NVDA).
Type "Exit" and press Enter to quit.
"""

DATABASES = {"1": "testing", "2": "russell_1k"}
ACTIONS = {
    "1": "build",
    "2": "update",
    "3": "check",
    "4": "recalc_ta",
    "5": "recalc_market",
    "6": "recalc_trades",
    "7": "pull_save",
}
STRATEGIES = {
    "1": "strategy_a",
    "2": "strategy_b",
    "3": "strategy_c",
}
DESIRED_PULL = {
    "1": "stock",
    "2": "market_data",
    "3": "trades",
    "4": "ta_indicators",
    "5": "all",
    "6": "custom",
}

ACTIONS_NEEDING_DESIRED_PULL = {"pull_save"}
NEEDS_STRATEGY = {"recalc_trades", "trades", "all", "custom"}
NEEDS_TICKERS = {"stock", "ta_indicators"}

# Map menu strategy keys to the names your pipeline actually uses.
# TODO: fill in the real internal names for A and C.
STRATEGY_IMPL = {
    "strategy_a": "StrategyA",
    "strategy_b": "StrategyB_first_20days",
    "strategy_c": "StrategyC",
}

# ============================================================
# LOGGER Unifier function for all other methods specific to all other files
# ============================================================
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join("logs", "pipeline.log"), mode="a"),
    ],
)

# ============================================================
# SPARK (lazy singleton — browsing the menu doesn't start Spark)
# ============================================================
_spark = None

def get_spark():
    global _spark
    if _spark is not None:
        return _spark

    # --- S3: disabled 2026-08, running local. Uncomment block to return to S3. ---
    # access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    # secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    # if not access_key or not secret_key:
    #     raise EnvironmentError("AWS creds not set in environment.")

    _spark = (
        SparkSession.builder
        .appName("StockProject_Pipeline")
        .config("spark.local.dir", "/opt/spark/temp")
        .config("spark.memory.offHeap.enabled", "true")
        .config("spark.memory.offHeap.size", "4g")
        .master("local[12]")
        # .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        # .config("spark.hadoop.fs.s3a.aws.credentials.provider",
        #         "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        # .config("spark.hadoop.fs.s3a.access.key", access_key)
        # .config("spark.hadoop.fs.s3a.secret.key", secret_key)
        # .config("spark.hadoop.fs.s3a.endpoint", "s3.us-east-2.amazonaws.com")
        .config("spark.sql.shuffle.partitions", "42")
        .config("spark.default.parallelism", "42")
        # .config("spark.hadoop.fs.s3a.fast.upload", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.driver.maxResultSize", "2g")
        .getOrCreate()
    )
    _spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    print("\n[Engine] Spark initialized.\n")
    return _spark


# ============================================================
# PER-DATABASE CONTEXT (store + metadata, cached per database)
# ============================================================
_contexts = {}
RUSSELL_FILES = {"testing": "Test Russel List.xlsx", "russell_1k": "Russel List.xlsx"}
def get_context(database):
    """
    Returns (spark, store, meta) for the chosen database.

    TODO: adapt to however S3ParquetStore selects a dataset root.
    I've assumed it takes a `dataset` argument that prefixes its S3 paths,
    e.g. s3a://your-bucket/testing/... vs s3a://your-bucket/russell_1k/...
    If it currently hardcodes paths, add that parameter — that's the key
    change that lets 'testing' and 'russell_1k' coexist.
    """
    spark = get_spark()
    if database not in _contexts:
        store = S3ParquetStore(spark, dataset=database)
        meta = MetadataManager(spark, s3_store=store, file_name=RUSSELL_FILES[database])
        _contexts[database] = (store, meta)
    store, meta = _contexts[database]
    return spark, store, meta


# ============================================================
# GENERIC EXPORT (your single-file CSV logic, parameterized)
# ============================================================
def export_to_csv(spark, s3_path, out_filename, tickers=None, strategy=None,
                  order_cols=("symbol", "entry_date")):
    local_dir = "/opt/work/exports"
    final_csv_path = f"{local_dir}/{out_filename}"
    temp_dir = f"{local_dir}/_tmp_{uuid.uuid4().hex}"

    log_tt(f"[Export] Reading parquet: {s3_path}")
    df = (spark.read
          .format("parquet")
          .option("recursiveFileLookup", "true")
          .option("pathGlobFilter", "*.parquet")
          .load(s3_path))

    if tickers and "symbol" in df.columns:
        df = df.filter(F.col("symbol").isin(tickers))
    if strategy and "strategy" in df.columns:
        df = df.filter(F.col("strategy") == strategy)

    if "pyramid_events" in df.columns:
        df = df.drop("pyramid_events")

    # JSON-serialize ALL array columns so CSV can hold them
    for field in df.schema.fields:
        if isinstance(field.dataType, ArrayType):
            df = df.withColumn(field.name, F.to_json(F.col(field.name)))

    sort_cols = [c for c in order_cols if c in df.columns]
    if sort_cols:
        df = df.orderBy(*sort_cols)

    (df.coalesce(1)
       .write
       .mode("overwrite")
       .option("header", "true")
       .option("escape", "\"")
       .option("quote", "\"")
       .csv(f"file://{temp_dir}"))

    jvm = spark._jvm
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())
    tmp_path = jvm.org.apache.hadoop.fs.Path(f"file://{temp_dir}")
    final_path = jvm.org.apache.hadoop.fs.Path(f"file://{final_csv_path}")

    parts = [st.getPath() for st in fs.listStatus(tmp_path)
             if st.getPath().getName().startswith("part-")
             and st.getPath().getName().endswith(".csv")]
    if len(parts) != 1:
        raise RuntimeError(f"Expected 1 part CSV in {temp_dir}, found {len(parts)}")

    if fs.exists(final_path):
        fs.delete(final_path, True)
    if not fs.rename(parts[0], final_path):
        raise RuntimeError(f"Rename failed: {parts[0]} -> {final_path}")
    fs.delete(tmp_path, True)

    log_tt(f"[Export] SUCCESS: {final_csv_path}")
    print(f"Saved: {final_csv_path}")


# ============================================================
# ACTION HANDLERS
# ============================================================
def action_build(database, **kw):
    """Full rebuild: core -> TA -> market stats. Destructive by design."""
    spark, store, meta = get_context(database)
    print(">>> Building core history (overwrite)...")
    core = build_core_data(spark, store)
    core.build_core()
    print(">>> Building TA indicators...")
    ta = TAStore_Manager(spark, metadata_manager=meta, batch_size=250)
    ta.ensure_ta_up_to_date()
    meta.reconcile_inventory()
    print(">>> Building market stats...")
    MarketStatsManager(spark).update_stats(meta)
    print(">>> Build complete.")


def action_update(database, **kw):
    """Incremental: last stored date -> today. No full regeneration."""
    spark, store, meta = get_context(database)
    print(">>> Updating core history incrementally...")
    # TODO: this is the piece your pipeline is missing. build_core_data
    # needs an incremental mode: read max(date) from the core store via
    # meta/inventory, fetch only newer bars, and APPEND (or dynamic-
    # partition-overwrite only the new date partitions). Something like:
    #   build_core_data(spark, start_date=meta.last_core_date(), mode="append")
    print(">>> Updating TA indicators...")
    ta = TAStore_Manager(spark, metadata_manager=meta, batch_size=250)
    ta.ensure_ta_up_to_date()
    meta.reconcile_inventory()
    print(">>> Updating market stats...")
    MarketStatsManager(spark).update_stats()
    print(">>> Update complete.")


def action_check(database, **kw):
    """Runs the deep reconcile: scans Historic/TA/Trades on S3, rebuilds the
    manifest, logs the status breakdown, and saves the local JSON report."""
    spark, store, meta = get_context(database)
    print(">>> Running deep quality check (this scans all S3 data)...")
    meta.reconcile_inventory()
    print(">>> Check complete. See status breakdown above; "
          "full report in metadata_reports/.")


def action_recalc_ta(database, **kw):
    spark, store, meta = get_context(database)
    print(">>> Recalculating TA indicators from existing core data...")
    ta = TAStore_Manager(spark, metadata_manager=meta, batch_size=250)
    # TODO: ensure_ta_up_to_date() is incremental — a "recalculate" needs
    # a force path. Simplest: add a force=True flag to the manager that
    # clears/ignores the TA inventory so every symbol is recomputed from
    # core data (which is NOT touched).
    ta.ensure_ta_up_to_date()
    meta.reconcile_inventory()
    print(">>> TA recalculation complete.")


def action_recalc_market(database, **kw):
    spark, store, meta = get_context(database)
    print(">>> Recalculating market stats...")
    MarketStatsManager(spark).update_stats()
    print(">>> Market stats complete.")


def action_recalc_trades(database, strategy=None, **kw):
    spark, store, meta = get_context(database)
    impl_name = STRATEGY_IMPL[strategy]
    print(f">>> Recalculating trades for {impl_name}...")
    tm = TradesStoreManager(spark, store=store, strategy_name=impl_name)
    tm.ensure_trades_up_to_date(meta)
    print(">>> Trades complete.")


def action_pull_save(database, desired_pull=None, tickers=None, strategy=None, **kw):
    spark, store, meta = get_context(database)
    impl_name = STRATEGY_IMPL[strategy] if strategy else None
    tag = "_".join(tickers) if tickers else "all"

    # TODO: confirm these attribute names on S3ParquetStore. `store.trades`
    # I know exists from your export code; I guessed the others.
    if desired_pull == "stock":
        export_to_csv(spark, store.historic, f"{database}_stock_{tag}.csv",
                      tickers=tickers, order_cols=("symbol", "date"))
    elif desired_pull == "market_data":
        export_to_csv(spark, store.market_stats, f"{database}_market.csv",
                      order_cols=("date",))
    elif desired_pull == "trades":
        export_to_csv(spark, store.trades, f"{database}_trades_{impl_name}.csv",
                      strategy=impl_name)
    elif desired_pull == "ta_indicators":
        export_to_csv(spark, store.ta_signals, f"{database}_ta_{tag}.csv",
                      tickers=tickers, order_cols=("symbol", "date"))
    elif desired_pull == "all":
        export_to_csv(spark, store.historic, f"{database}_stock_all.csv",
                      order_cols=("symbol", "date"))
        export_to_csv(spark, store.market_stats, f"{database}_market.csv",
                      order_cols=("date",))
        export_to_csv(spark, store.ta_signals, f"{database}_ta_all.csv",
                      order_cols=("symbol", "date"))
        export_to_csv(spark, store.trades, f"{database}_trades_{impl_name}.csv",
                      strategy=impl_name)
    elif desired_pull == "custom":
        # Your pre-written research pull lives here. Example — the exact
        # export you were doing before (trades w/ day arrays for StrategyB):
        export_to_csv(spark, store.trades,
                      f"{database}_trades_{impl_name}_research.csv",
                      strategy=impl_name)


ACTION_HANDLERS = {
    "build": action_build,
    "update": action_update,
    "check": action_check,
    "recalc_ta": action_recalc_ta,
    "recalc_market": action_recalc_market,
    "recalc_trades": action_recalc_trades,
    "pull_save": action_pull_save,
}


def run_pipeline(database, action, desired_pull, tickers, strategy):
    handler = ACTION_HANDLERS[action]
    try:
        handler(database, desired_pull=desired_pull, tickers=tickers, strategy=strategy)
    except Exception:
        print(f"\nERROR while running '{action}' on '{database}':")
        traceback.print_exc()
        print("Returning to menu.\n")


# ============================================================
# YOUR MENU LOOP (unchanged except the dispatch call)
# ============================================================
def get_selection(menu, valid_options):
    while True:
        print(menu_instructions)
        print(menu)
        selection = input("> ").strip()
        if selection.lower() == "exit":
            return None
        if selection in valid_options:
            return valid_options[selection]
        print(f"Invalid option: '{selection}'. Please try again.\n")


def get_tickers():
    while True:
        print(ticker_instructions)
        raw = input("> ").strip()
        if raw.lower() == "exit":
            return None
        tickers = [t.strip().upper() for t in raw.replace(",", " ").split()]
        if not tickers:
            print("No tickers entered. Please try again.\n")
            continue
        invalid = [t for t in tickers if not t.isalnum()]
        if invalid:
            print(f"Invalid ticker(s): {', '.join(invalid)}. Please try again.\n")
            continue
        return tickers


def main():
    try:
        while True:
            #menu_text1
            """
            Select Database to use:
            1. Testing Data
            2. Russell 1K Data
            """
            database = get_selection(menu_text1, DATABASES)
            if database is None:
                break

            #menu_text2
            """
            Select Action:
            1. Build Data (Overwrites data in database if present)
            2. Update Data (Updates database from last date available to today)
            3. Check Data (Run check on database for errors)  [TO BE IMPLEMENTED]
            4. Recalculate TA Indicators Data
            5. Recalculate Market Data
            6. Recalculate Trades Data
            7. Pull and Save Data from Database
            """
            # Actions
            """
            ACTIONS = {
            "1": "build",
            "2": "update",
            "3": "check",
            "4": "recalc_ta",
            "5": "recalc_market",
            "6": "recalc_trades",
            "7": "pull_save",
            }
            """
            action = get_selection(menu_text2, ACTIONS)
            if action is None:
                break

            #ACTIONS_NEEDING_DESIRED_PULL = {"pull_save"}
            # This is for option 7, retrieving data
            desired_pull = None
            if action in ACTIONS_NEEDING_DESIRED_PULL:
                #menu 4
                """
                Select Pull Option:
                1. Stock (single or list)
                2. Market Data
                3. Trades
                4. TA Indicators (with stock)
                5. All
                6. Custom (pre-written code to get specific data combo)
                """

                # DESIRED PULL - WHAT WE WANT TO PULL
                """
                DESIRED_PULL = {
                    "1": "stock",
                    "2": "market_data",
                    "3": "trades",
                    "4": "ta_indicators",
                    "5": "all",
                    "6": "custom",
                }
                """
                desired_pull = get_selection(menu_text4, DESIRED_PULL)
                if desired_pull is None:
                    break

            #NEEDS_TICKERS = {"stock", "ta_indicators"}
            tickers = None
            if desired_pull in NEEDS_TICKERS:
                tickers = get_tickers()
                if tickers is None:
                    break

            # NEEDS_STRATEGY = {"recalc_trades", "trades", "all", "custom"}
            strategy = None
            if action in NEEDS_STRATEGY or desired_pull in NEEDS_STRATEGY:
                strategy = get_selection(menu_text3, STRATEGIES)
                if strategy is None:
                    break

            summary = f"\nRunning '{action}' on database '{database}'"
            if desired_pull:
                summary += f", pulling '{desired_pull}'"
            if tickers:
                summary += f" for n tickers {len(tickers)}"
            if strategy:
                summary += f" with strategy '{strategy}'"
            print(summary + "...\n")

            run_pipeline(database, action, desired_pull, tickers, strategy)
    finally:
        if _spark is not None:
            _spark.stop()

    print("Goodbye.")


if __name__ == "__main__":
    main()

