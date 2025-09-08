import polars as pl
from pyarrow import nulls

wide = pl.read_parquet("data/edgar/paragraph_scores/date=*/scores.parquet")
print(
    wide.select([
        pl.col("MDA_pos").mean().alias("MDA_pos_mean"),
        pl.col("MDA_pos").quantile(0.5).alias("MDA_pos_median"),
        pl.col("MDA_pos").min().alias("MDA_pos_min"),
        pl.col("MDA_pos").max().alias("MDA_pos_max"),
    ]))