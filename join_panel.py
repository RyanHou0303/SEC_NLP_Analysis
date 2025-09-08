import os,glob
import polars as pl
import yfinance as yf
from datetime import datetime
import pandas as pd
SCORE_DIR = "/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/paragraph_scores"
UNIVERSE_CSV = "/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/universe/tickers.csv"
OUT_DIR      = "data/panel"
OUT_FILE = f"{OUT_DIR}/panel.parquet"

def load_scores(scores_dir = SCORE_DIR)->pl.DataFrame:
    parts = []
    for fp in glob.glob(f"{scores_dir}/date=*/scores.parquet"):
        df = pl.read_parquet(fp)

        keep = [c for c in ["cik","ticker","month","RF_sent_delta","MDA_pos","RF_uncert"] if c in df.columns]
        if not keep:
            continue
        df = df.select(keep).rename({"month":"date"})
        parts.append(df)
    if not parts:
        return pl.DataFrame(schema={"cik":pl.int64,"ticker":pl.Utf8,"date":pl.Utf8,"RF_sent_delta":pl.Float64,"MDA_pos":pl.Float64,"RF_uncert":pl.Float64})
    return pl.concat(parts).unique(subset=["ticker","date"],keep="first")
def month_end_prices(tickers,start="2018-01-01",end=None)->pl.DataFrame:
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    data = yf.download(
        tickers, start=start, end=end,
        auto_adjust=True, progress=False, interval="1mo"
    )
    px = data["Close"] if isinstance(data, pd.DataFrame) else data
    if isinstance(px, pd.Series):
        t = tickers if isinstance(tickers, str) else tickers[0]
        px = px.to_frame(name=t)

    long = (
        px.reset_index()  # 索引(Date)变成列
        .melt(id_vars="Date", var_name="ticker", value_name="price")
        .dropna(subset=["price"])
    )
    long["Date"] = pd.to_datetime(long["Date"], errors="coerce")
    df = (pl.from_pandas(long)
          .sort(["ticker", "Date"])
          .with_columns([
        pl.col("Date").dt.strftime("%Y-%m").alias("date"),
        pl.col("price").pct_change().over("ticker").alias("ret1m"),
        pl.col("price").pct_change().over("ticker").shift(-1).alias("ret1m_fwd"),
    ])
          .select(["date", "ticker", "price", "ret1m", "ret1m_fwd"])
          )

    print(df.drop_nulls(subset=["price"]))
    return df.drop_nulls(subset=["price"])
def main():
    os.makedirs(OUT_DIR,exist_ok=True)
    scores = load_scores()
    if scores.height == 0:
        print("No scores found. Run pipelines/finbert_score.py first")
        return
    uni = pl.read_csv(UNIVERSE_CSV)["ticker"].to_list()
    prices = month_end_prices(uni,start="2018-01-01")
    panel = scores.join(prices.select(["ticker","date","price","ret1m_fwd"]),on=["ticker","date"],how="inner")
    panel.write_parquet(OUT_FILE)
    print(panel)
    print(f"Saved panel: {OUT_FILE} (rows = {panel.height}")
if __name__ == "__main__":
    main()




