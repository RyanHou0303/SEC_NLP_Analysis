# backtest/group_longshort.py
import os
import numpy as np
import pandas as pd
import polars as pl

PANEL_PATH = "data/panel/panel.parquet"
COST_BPS   = 15  # 单边交易成本

def load_panel(path=PANEL_PATH) -> pd.DataFrame:
    df = pl.read_parquet(path)
    need = [c for c in ["ticker","date","RF_sent_delta","MDA_pos","RF_uncert","ret1m_fwd"] if c in df.columns]
    df = df.select(need).drop_nulls(subset=["ticker","date","ret1m_fwd"])
    # 保证是 pandas，且 date 为字符串(月份)或可排序的 dtype
    out = df.to_pandas()
    return out

def add_zscores_and_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """用 transform 做每月截面 z-score，并合成 TextAlpha；样本<2时返回 NaN。"""
    out = df.copy()

    def z_tr(s: pd.Series) -> pd.Series:
        # 每个截面：至少2个非空，否则全 NaN；否则 (x-mean)/std
        if s.notna().sum() < 2:
            return pd.Series(np.nan, index=s.index)
        sd = s.std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return pd.Series(np.nan, index=s.index)
        return (s - s.mean()) / sd

    for c in ["RF_sent_delta", "MDA_pos", "RF_uncert"]:
        if c in out.columns:
            out[c + "_z"] = out.groupby("date", observed=True)[c].transform(z_tr)
        else:
            out[c + "_z"] = np.nan

    # 合成 TextAlpha；三项全 NaN 的行 → TextAlpha 设 NaN
    base = (out["RF_sent_delta_z"].fillna(0.0)
            + 0.5 * out["MDA_pos_z"].fillna(0.0)
            - 0.5 * out["RF_uncert_z"].fillna(0.0))
    all_nan = out[["RF_sent_delta_z","MDA_pos_z","RF_uncert_z"]].isna().all(axis=1)
    out["TextAlpha"] = base.mask(all_nan, np.nan)
    return out

def monthly_ic(df: pd.DataFrame) -> pd.DataFrame:
    """按月算 Spearman IC（截面必须有≥2个不同的 TextAlpha & 收益）。"""
    ics = []
    for d, g in df.groupby("date", sort=True, observed=True):
        g = g.dropna(subset=["TextAlpha","ret1m_fwd"])
        if g["TextAlpha"].nunique() < 2 or g["ret1m_fwd"].nunique() < 2:
            continue
        ic = g["TextAlpha"].corr(g["ret1m_fwd"], method="spearman")
        if pd.notna(ic):
            ics.append({"date": d, "ic": float(ic)})
    return pd.DataFrame(ics, columns=["date","ic"]).sort_values("date") if ics else pd.DataFrame(columns=["date","ic"])

def decile_long_short(df: pd.DataFrame, cost_bps=COST_BPS) -> pd.DataFrame:
    """自适应分组（样本少用 3 或 5 组），计算多空净收益并计入换手成本。"""
    rets, prev_long, prev_short = [], set(), set()
    for d, g in df.groupby("date", sort=True, observed=True):
        g = g.dropna(subset=["TextAlpha","ret1m_fwd"]).copy()
        n = len(g)
        if n < 5:
            continue
        bins = 10 if n >= 50 else (5 if n >= 15 else 3)
        q = pd.qcut(g["TextAlpha"].rank(method="first"), bins, labels=False, duplicates="drop")
        g["decile"] = q
        long  = g[g["decile"] == g["decile"].max()]
        short = g[g["decile"] == g["decile"].min()]
        gross = long["ret1m_fwd"].mean() - short["ret1m_fwd"].mean()

        long_set, short_set = set(long["ticker"]), set(short["ticker"])
        # 简单的组合级换手率估计（对称差）
        churn = (len(long_set ^ prev_long) / max(1, len(long_set))
                 + len(short_set ^ prev_short) / max(1, len(short_set))) / 2.0
        prev_long, prev_short = long_set, short_set

        cost = (cost_bps / 1e4) * churn
        rets.append({"date": d, "ls_gross": gross, "ls_net": gross - cost,
                     "turnover": churn, "cost": cost})
    return pd.DataFrame(rets, columns=["date","ls_gross","ls_net","turnover","cost"]).sort_values("date") if rets else pd.DataFrame(columns=["date","ls_gross","ls_net","turnover","cost"])

def summarize(ic_df: pd.DataFrame, ls_df: pd.DataFrame) -> dict:
    out = {}
    if not ic_df.empty:
        ic = ic_df["ic"]
        out["IC_mean"] = ic.mean()
        out["IC_tstat"] = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if ic.std(ddof=1) > 0 else np.nan
        out["IC_hit_ratio"] = (ic > 0).mean()
    if not ls_df.empty:
        mu, sd = ls_df["ls_net"].mean(), ls_df["ls_net"].std(ddof=1)
        out["LS_IR_monthly"] = (mu / sd) if sd > 0 else np.nan
        out["LS_IR_annualized"] = out["LS_IR_monthly"] * np.sqrt(12) if sd > 0 else np.nan
        out["Avg_turnover"] = ls_df["turnover"].mean()
        out["Avg_cost_bps"] = ls_df["cost"].mean() * 1e4
        out["Cum_return_net_%"] = 100 * (ls_df["ls_net"] + 1).prod() - 100
    return out

def main():
    if not os.path.exists(PANEL_PATH):
        print("Panel not found. Run pipelines/join_panel.py first.")
        return

    df = load_panel(PANEL_PATH)

    # 用 transform 做 z-score，避免 GroupBy.apply 的坑与 FutureWarning
    df = add_zscores_and_alpha(df)

    ic_df = monthly_ic(df)
    ls_df = decile_long_short(df, COST_BPS)
    summary = summarize(ic_df, ls_df)

    print("\n=== IC (Spearman) ===")
    print(ic_df.tail(5) if not ic_df.empty else "No valid months for IC.")

    print("\n=== Long-Short Summary (costed) ===")
    if summary:
        for k, v in summary.items():
            print(f"{k}: {v:.4f}" if isinstance(v, (int,float,np.floating)) else f"{k}: {v}")
    else:
        print("No valid months for long-short.")

if __name__ == "__main__":
    main()
