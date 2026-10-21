import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from s3_store import S3ParquetStore
import os


class Backtester:
    def __init__(self, spark):
        self.spark = spark
        self.store = S3ParquetStore(spark)

    def load_trade_data(self):
        """Reads trades from S3, filters for closed trades, and preps columns."""
        print(">>> Reading trades from storage...")
        try:
            trades_df = self.spark.read.parquet(self.store.trades)
        except Exception as e:
            print(f"Error reading trades: {e}")
            return None

        # Convert to Pandas (Filter for CLOSED trades only)
        pdf = trades_df.filter("is_open = false").toPandas()

        if pdf.empty:
            print("No closed trades found.")
            return None

        # Calculate Realized PnL %
        # Avoid division by zero
        pdf = pdf[pdf['entry_price'] > 0]
        pdf['pnl_pct'] = (pdf['exit_price'] - pdf['entry_price']) / pdf['entry_price']

        # Extract Exit Year for grouping
        pdf['exit_year'] = pd.to_datetime(pdf['exit_date']).dt.year

        return pdf

    def calculate_metrics(self, pdf):
        """Calculates performance stats for any given DataFrame of trades."""
        if pdf.empty:
            return None

        total_trades = len(pdf)

        # Win/Loss Stats
        wins = pdf[pdf['pnl_pct'] > 0]
        losses = pdf[pdf['pnl_pct'] <= 0]

        win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else 0.0
        avg_win_pct = wins['pnl_pct'].mean() * 100 if not wins.empty else 0.0
        avg_loss_pct = losses['pnl_pct'].mean() * 100 if not losses.empty else 0.0

        # Profit Factor
        gross_profit = wins['pnl_pct'].sum()
        gross_loss = abs(losses['pnl_pct'].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss != 0 else float('inf')

        # Sharpe Ratio (Per Trade)
        std_dev = pdf['pnl_pct'].std()
        mean_ret = pdf['pnl_pct'].mean()
        sharpe = (mean_ret / std_dev) if std_dev > 0 else 0.0

        # Equity Curve & Drawdown (Simulated for this specific period)
        # Sort by exit date to get correct sequence
        pdf_sorted = pdf.sort_values("exit_date").copy()

        # Compound Returns: Start at 1.0
        pdf_sorted['equity_curve'] = (1 + pdf_sorted['pnl_pct']).cumprod()

        # Total Return for this period
        total_return_pct = (pdf_sorted['equity_curve'].iloc[-1] - 1) * 100

        # Drawdown
        pdf_sorted['peak'] = pdf_sorted['equity_curve'].cummax()
        pdf_sorted['drawdown'] = (pdf_sorted['peak'] - pdf_sorted['equity_curve']) / pdf_sorted['peak']
        max_drawdown_pct = pdf_sorted['drawdown'].max() * 100
        if pd.isna(max_drawdown_pct): max_drawdown_pct = 0.0

        return {
            "Total Trades": total_trades,
            "Win Rate": f"{win_rate:.2f}%",
            "Profit Factor": f"{profit_factor:.2f}",
            "Sharpe (Trade)": f"{sharpe:.3f}",
            "Total Return": f"{total_return_pct:.2f}%",
            "Max Drawdown": f"{max_drawdown_pct:.2f}%",
            "Avg Win": f"{avg_win_pct:.2f}%",
            "Avg Loss": f"{avg_loss_pct:.2f}%"
        }

    def run_analysis(self):
        df = self.load_trade_data()
        if df is None: return

        # 1. Overall Summary
        print("\n" + "=" * 50)
        print(" OVERALL STRATEGY PERFORMANCE")
        print("=" * 50)
        overall_stats = self.calculate_metrics(df)
        overall_df = pd.DataFrame([overall_stats])
        print(overall_df.transpose().to_string(header=False))

        # 2. Yearly Breakdown
        print("\n" + "=" * 50)
        print(" YEARLY BREAKDOWN")
        print("=" * 50)

        yearly_records = []
        years = sorted(df['exit_year'].unique())

        for year in years:
            year_df = df[df['exit_year'] == year]
            stats = self.calculate_metrics(year_df)
            stats["Year"] = year  # Add Year column
            yearly_records.append(stats)

        yearly_summary_df = pd.DataFrame(yearly_records)

        # Reorder columns to put Year first
        cols = ["Year"] + [c for c in yearly_summary_df.columns if c != "Year"]
        yearly_summary_df = yearly_summary_df[cols]

        print(yearly_summary_df.to_string(index=False))
        print("=" * 50 + "\n")


# ==========================================
# RUNNER
# ==========================================
if __name__ == "__main__":
    # Setup Spark
    os.environ["JAVA_HOME"] = "/usr/local/openjdk-11"
    os.environ["SPARK_HOME"] = "/opt/spark"
    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        "--jars /opt/spark/jars/hadoop-aws-3.3.2.jar,"
        "/opt/spark/jars/aws-java-sdk-bundle-1.12.295.jar pyspark-shell"
    )

    # CREDENTIALS
    os.environ["AWS_ACCESS_KEY_ID"] = "AKIAQF73E5TWCQTH7K4K"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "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"

    print(">>> Initializing Spark...")
    spark = SparkSession.builder \
        .appName("StrategyB-Backtest") \
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider") \
        .config("spark.hadoop.fs.s3a.access.key", os.environ["AWS_ACCESS_KEY_ID"]) \
        .config("spark.hadoop.fs.s3a.secret.key", os.environ["AWS_SECRET_ACCESS_KEY"]) \
        .config("spark.hadoop.fs.s3a.endpoint", "s3.us-east-2.amazonaws.com") \
        .master("local[*]") \
        .getOrCreate()

    analyzer = Backtester(spark)
    analyzer.run_analysis()

    spark.stop()