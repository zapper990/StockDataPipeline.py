import os
import dash
from dash import Dash, html, dcc, dash_table, Input, Output
import pandas as pd
from pyspark.sql import SparkSession, functions as F
from s3_store import S3ParquetStore
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------
# 1) Setup & Auth
# -----------------------------------------------------------
os.environ["JAVA_HOME"] = "/usr/local/openjdk-11"
os.environ["SPARK_HOME"] = "/opt/spark"
os.environ["PYSPARK_SUBMIT_ARGS"] = (
    "--jars /opt/spark/jars/hadoop-aws-3.3.2.jar,"
    "/opt/spark/jars/aws-java-sdk-bundle-1.12.295.jar pyspark-shell"
)

# CREDENTIALS
os.environ["AWS_ACCESS_KEY_ID"] = "AKIAQF73E5TWCQTH7K4K"
os.environ["AWS_SECRET_ACCESS_KEY"] = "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"

spark = SparkSession.builder \
    .appName("StrategyB-Visualizer") \
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
    .config("spark.hadoop.fs.s3a.aws.credentials.provider", "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider") \
    .config("spark.hadoop.fs.s3a.access.key", os.environ["AWS_ACCESS_KEY_ID"]) \
    .config("spark.hadoop.fs.s3a.secret.key", os.environ["AWS_SECRET_ACCESS_KEY"]) \
    .config("spark.hadoop.fs.s3a.endpoint", "s3.us-east-2.amazonaws.com") \
    .getOrCreate()

store = S3ParquetStore(spark)

# -----------------------------------------------------------
# 2) Load Trade List
# -----------------------------------------------------------
print(f"[UI] Loading Trade List from {store.trades}...")
try:
    trades_pdf = spark.read.parquet(store.trades).where(F.col("strategy") == "b").toPandas()
    if not trades_pdf.empty:
        trades_pdf["entry_date"] = pd.to_datetime(trades_pdf["entry_date"]).dt.date
        trades_pdf = trades_pdf.sort_values("entry_date", ascending=False)
        print(f"[UI] Loaded {len(trades_pdf)} trades.")
    else:
        print("[UI] Trades table is empty.")
except Exception as e:
    print(f"[UI] Warning: Could not load trades. {e}")
    trades_pdf = pd.DataFrame()


# -----------------------------------------------------------
# 3) Data Loader
# -----------------------------------------------------------
def load_plot_data(symbol, start_date, end_date):
    s_year = pd.to_datetime(start_date).year
    e_year = pd.to_datetime(end_date).year

    # 1. Candles
    try:
        h_df = spark.read.parquet(store.historic).where(
            (F.col("symbol") == symbol) &
            (F.col("year").between(s_year, e_year))
        ).select("timestamp", "open", "high", "low", "close").toPandas()
    except:
        return pd.DataFrame()

    # 2. TA Signals
    try:
        ta_schema = spark.read.parquet(store.ta_signals).columns

        cols_to_fetch = ["timestamp", "senkou_span_a", "senkou_span_b", "tenkan_sen", "kijun_sen", "chikou_span"]
        optional_cols = ["MACD", "signal", "adx", "bb_upper", "bb_lower", "bb_middle", "H_Volatility30"]

        for c in optional_cols:
            if c in ta_schema:
                cols_to_fetch.append(c)

        t_df = spark.read.parquet(store.ta_signals).where(
            (F.col("symbol") == symbol) &
            (F.col("year").between(s_year, e_year))
        ).select(*cols_to_fetch).toPandas()

    except Exception as e:
        print(f"TA Load Error: {e}")
        t_df = pd.DataFrame()

    # 3. Merge
    if not h_df.empty and not t_df.empty:
        full_df = pd.merge(h_df, t_df, on="timestamp", how="left")
    else:
        full_df = h_df

    if not full_df.empty:
        full_df["timestamp"] = pd.to_datetime(full_df["timestamp"])
        mask = (full_df["timestamp"].dt.date >= pd.to_datetime(start_date).date()) & \
               (full_df["timestamp"].dt.date <= pd.to_datetime(end_date).date())
        full_df = full_df.loc[mask].sort_values("timestamp")

    return full_df


# -----------------------------------------------------------
# 4) Layout
# -----------------------------------------------------------
app = Dash(__name__)

default_start = trades_pdf["entry_date"].min() if not trades_pdf.empty else pd.to_datetime("2024-01-01").date()
default_end = pd.Timestamp.today().date()

app.layout = html.Div([
    html.H2("Strategy B Dashboard (Multi-Factor Analysis)"),

    html.Div([
        dcc.DatePickerRange(
            id="date-range",
            start_date=default_start,
            end_date=default_end,
            display_format="YYYY-MM-DD"
        ),
        html.Span("  Select a trade to view details:", style={"marginLeft": "20px"})
    ], style={"marginBottom": "20px"}),

    dcc.Loading(dcc.Graph(id="price-chart", style={"height": "1000px"}), type="circle"),

    dash_table.DataTable(
        id="trade-table",
        columns=[{"name": i, "id": i} for i in
                 ["symbol", "entry_date", "exit_date", "entry_price", "exit_price", "is_open"]],
        data=trades_pdf.to_dict("records"),
        page_size=8,
        row_selectable="single",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left"},
        selected_rows=[0] if not trades_pdf.empty else []
    )
], style={"padding": "20px"})


# -----------------------------------------------------------
# 5) Callback
# -----------------------------------------------------------
@app.callback(
    Output("price-chart", "figure"),
    Input("trade-table", "selected_rows"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date")
)
def update_chart(sel_rows, start_date, end_date):
    if not trades_pdf.empty and sel_rows:
        row = trades_pdf.iloc[sel_rows[0]]
        symbol = row["symbol"]
    else:
        return go.Figure(layout=dict(title="No Trade Selected"))

    df = load_plot_data(symbol, start_date, end_date)
    if df.empty:
        return go.Figure(layout=dict(title=f"No data for {symbol}"))

    # Create Subplots
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.2, 0.2, 0.6],
        subplot_titles=('MACD & ADX', 'Volatility', 'Price & Strategy')
    )

    # === ROW 1: MACD & ADX ===
    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['MACD'],
                                 line=dict(color='orange', width=1), name='MACD'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['signal'],
                                 line=dict(color='royalblue', width=1), name='Signal'), row=1, col=1)
    if "adx" in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['adx'],
                                 line=dict(color='red', width=1), name='ADX'), row=1, col=1)

    # === ROW 2: Volatility ===
    if "H_Volatility30" in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['H_Volatility30'],
                                 line=dict(color='gray', width=1), name='Hist Vol (30)'), row=2, col=1)

    # === ROW 3: PRICE ===

    # Bollinger Bands (Upper, Middle, Lower)
    if "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['bb_upper'],
                                 line=dict(color='gray', width=1, dash='dot'), name='BB Upper'), row=3, col=1)
    if "bb_lower" in df.columns:
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['bb_lower'],
                                 line=dict(color='gray', width=1, dash='dot'), name='BB Lower'), row=3, col=1)
    if "bb_middle" in df.columns:  # <--- NEW: Middle Band
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['bb_middle'],
                                 line=dict(color='blue', width=1), name='BB Middle'), row=3, col=1)

    # Ichimoku Cloud (Green/Red Logic)
    if "senkou_span_a" in df.columns:
        cloud_x = df['timestamp'] + pd.Timedelta(days=26)

        a = df['senkou_span_a']
        b = df['senkou_span_b']

        # Create Helper Series for Conditional Filling
        # Logic: If A > B, fill A down to B (Green). If B > A, fill B down to A (Red).
        a_helper = b.where(a > b, a)
        b_helper = a.where(b > a, b)

        # Bullish Cloud (Green)
        fig.add_trace(go.Scatter(x=cloud_x, y=a_helper, line=dict(width=0), showlegend=False, hoverinfo='skip'), row=3,
                      col=1)
        fig.add_trace(go.Scatter(x=cloud_x, y=a, fill='tonexty', fillcolor='rgba(0, 255, 0, 0.3)',
                                 line=dict(width=0), name='Cloud Bullish', hoverinfo='skip'), row=3, col=1)

        # Bearish Cloud (Red)
        fig.add_trace(go.Scatter(x=cloud_x, y=b_helper, line=dict(width=0), showlegend=False, hoverinfo='skip'), row=3,
                      col=1)
        fig.add_trace(go.Scatter(x=cloud_x, y=b, fill='tonexty', fillcolor='rgba(255, 0, 0, 0.3)',
                                 line=dict(width=0), name='Cloud Bearish', hoverinfo='skip'), row=3, col=1)

        # Lines
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['tenkan_sen'],
                                 line=dict(color='blue', width=1), name="Tenkan"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df['timestamp'], y=df['kijun_sen'],
                                 line=dict(color='red', width=1), name="Kijun"), row=3, col=1)

        # Chikou (Shifted Back)
        chikou_x = df['timestamp'] - pd.Timedelta(days=26)
        fig.add_trace(go.Scatter(x=chikou_x, y=df['chikou_span'],
                                 line=dict(color='purple', width=1), name="Chikou"), row=3, col=1)

    # Candlesticks
    fig.add_trace(go.Candlestick(
        x=df['timestamp'], open=df['open'], high=df['high'],
        low=df['low'], close=df['close'], name='Price'
    ), row=3, col=1)

    # Trade Markers (ALL Trades for this Symbol)
    symbol_trades = trades_pdf[trades_pdf["symbol"] == symbol]

    for _, t_row in symbol_trades.iterrows():
        # Entry
        if pd.notnull(t_row["entry_date"]):
            entry_ts = pd.to_datetime(t_row["entry_date"]).timestamp() * 1000
            fig.add_vline(x=entry_ts, line_dash="dash", line_color="green", opacity=0.7, row=3, col=1)

        # Exit
        if pd.notnull(t_row.get("exit_date")):
            exit_ts = pd.to_datetime(t_row["exit_date"]).timestamp() * 1000
            fig.add_vline(x=exit_ts, line_dash="dash", line_color="red", opacity=0.7, row=3, col=1)

    # Formatting
    fig.update_layout(
        title=f"Analysis: {symbol} (All Historical Trades)",
        template="plotly_dark",
        height=1000,
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=False,
        xaxis3_rangeslider_visible=False
    )

    return fig


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)


