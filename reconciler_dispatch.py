from metadata_manager import MetadataManager
from russell_calendar import load_membership_long, header_to_date, DEFAULT_RUSSELL_FILE
import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import (col, lit, current_timestamp, current_date, to_date, date_add,
                                   date_sub,dayofweek,when, max as spark_max, min as spark_min,)

class Reconsiller(object):
    def __init__(self, spark: SparkSession, s3_store, file_name: str = DEFAULT_RUSSELL_FILE, log_level=logging.INFO):
        self.spark = spark
        self.store = s3_store
        self.file_name = file_name

        self.historic_path = self.store.historic
        self.ta_path = self.store.ta_signals
        self.trades_path = self.store.trades

        self.meta_data = MetadataManager()

        # env_suffix is 'DAYtest' or 'DAY1K'
        self.env_suffix = self.historic_path.rstrip("/").split("/")[-1].replace("historic", "")
        self.manifest_path = f"{self.store.base_dir_uri}/_manifest/inventory_{self.env_suffix}.parquet"

        self.logger = logging.getLogger("ReconsillerManager")
    def detect_status(self):
        metadata = MetadataManager(self.store, self.spark, self.store)
        meta_table = metadata.load_inventory()
        pass
    def NEED_KERNELS_solver(self, meta_table):
        kernels = meta_table[meta_table["status"] == "NEEDS_KERNEL"] # Returned null for time series
        kernels = kernels.select("symbol", "earliest_gap_start", "latest_gap_end")
        kernels["start"], kernels["end"] = max(kernels["earliest_gap_start"]),min(kernels["latest_gap_end"]) ]
        groups = kernels.groupby(["start", "end"])


