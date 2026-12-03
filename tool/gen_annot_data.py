#!/usr/bin/env python3
"""生成突破点标注工具的轻量数据文件（在 Kaggle 跑，拉原始 1m parquet）。

输出：/kaggle/working/annot_data_3m.parquet 和 annot_data_10m.parquet
列：close_time, cum, k80, k40, k20, ym（月份字符串）

数据范围：覆盖多时期（2025-2026 各选几个月，牛熊横盘混合）。
    - 2025: 03, 06, 09, 12
    - 2026: 01, 03, 06, 09, 11, 12
 每月 3m bar ~14,400 根 / 10m bar ~4,320 根，合计约 13万/4万行，文件 < 5MB。

累积涨跌 cum：从每月第一根 bar 起，sign(close[t]-close[t-1]) 累加（±1，忽略幅度）。
stoch：通达信口径 SMA(X,N,1)，K 周期 80/40/20，D 平滑 2，再平滑 2。
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import polars as pl

ROOT = os.environ.get("ANNOT_ROOT", "/tmp/bn_bt")
sys.path.insert(0, ROOT)

from morph.kd_trendline import sma_cn, fetch  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
MONTHS = os.environ.get("MONTHS", "2025-03,2025-06,2025-09,2025-12,2026-01,2026-03,2026-06,2026-09,2026-11,2026-12")
OUT_DIR = os.environ.get("ANNOT_OUT", "/kaggle/working")


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def stoch_k_full(high, low, close, n, sk=2, sd=2):
    hh = pl.Series(high).rolling_max(n).to_numpy()
    ll = pl.Series(low).rolling_min(n).to_numpy()
    raw = (close - ll) / np.clip(hh - ll, 1e-12, None) * 100
    k = sma_cn(sma_cn(raw, sk), sd)
    return k


def aggregate_1m_to_bar(df: pl.DataFrame, minutes: int) -> pl.DataFrame:
    ms = minutes * 60_000
    return (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(
                ct=pl.col("close_time").last(),
                high=pl.col("high").max(),
                low=pl.col("low").min(),
                close=pl.col("close").last(),
                cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= minutes * 0.8)
            .select("ct", "high", "low", "close"))


def build_dataset(df_1m: pl.DataFrame, months: list[str], minutes: int) -> pl.DataFrame:
    """对每月：合成 bar → 算累积涨跌 + 三层 stoch → 拼接。"""
    bars = aggregate_1m_to_bar(df_1m, minutes)
    bars = bars.with_columns(
        pl.col("ct").cast(pl.Datetime("ms")).dt.strftime("%Y-%m").alias("ym"))
    out = []
    for ym in months:
        month_df = bars.filter(pl.col("ym") == ym)
        if month_df.height < 1000:
            log(f"  跳过 {ym}（bar 不足 {month_df.height}）")
            continue
        c = month_df["close"].to_numpy()
        h = month_df["high"].to_numpy()
        l = month_df["low"].to_numpy()
        sign = np.r_[0, (np.diff(c) > 0).astype(np.int8) * 2 - 1]  # ±1
        cum = np.cumsum(sign).astype(np.float64)
        k80 = stoch_k_full(h, l, c, 80)
        k40 = stoch_k_full(h, l, c, 40)
        k20 = stoch_k_full(h, l, c, 20)
        part = pl.DataFrame({
            "close_time": month_df["ct"].to_numpy(),
            "cum": cum,
            "k80": k80,
            "k40": k40,
            "k20": k20,
            "ym": ym,
        })
        out.append(part)
        log(f"  {ym}: {month_df.height} bars, cum范围 [{cum.min():.0f}, {cum.max():.0f}]")
    return pl.concat(out)


def main():
    cache = "/tmp/kdtrend"
    os.makedirs(cache, exist_ok=True)
    years = sorted({m[:4] for m in MONTHS.split(",")})
    frames = []
    for y in years:
        name = f"{SYMBOL}_1m_klines_{y}.parquet"
        p = os.path.join(cache, name)
        if not os.path.exists(p) or os.path.getsize(p) < 1e6:
            log(f"下载 {name}")
            p = fetch(name)
        frames.append(pl.read_parquet(p).select("close_time", "high", "low", "close"))
    raw = pl.concat(frames).sort("close_time").unique(subset=["close_time"], keep="last")
    log(f"原始 {raw.height:,} 行")

    months = [m.strip() for m in MONTHS.split(",")]
    for mins in (3, 10):
        log(f"生成 {mins}m 数据...")
        ds = build_dataset(raw, months, mins)
        out_path = os.path.join(OUT_DIR, f"annot_data_{mins}m.parquet")
        ds.write_parquet(out_path)
        log(f"写入 {out_path} | {ds.height:,} 行 | {os.path.getsize(out_path) / 1e6:.2f} MB")

    log("DONE")


if __name__ == "__main__":
    main()
