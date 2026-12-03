#!/usr/bin/env python3
"""最小证伪实验：程序化 stoch 趋势线突破 → 未来 N 根同向占比 vs 随机基准。

不喂树模型、不加任何特征工程，只回答一个问题：
  如果机械地按人眼画法（pivot 连线突破）追同向单，事件合约的「同向命中率」
  是否显著高于「全体 bar 的上涨/下跌基准」？

信号（复用 morph/kd_trendline.py 逻辑，全部因果）：
  Stoch(n,k,d) 通达信口径 → pivot high/low（右侧 k 根确认）
  → 最近两个同向 pivot 连线 → 上破峰线做多 / 下破谷线做空
  多周期：SN = 80（原图口径）、40（×2）、20（×4）；各自独立出信号

标签（用户的口径）：
  每根 10m bar 简化为 ±1（sign(close[t+1]-close[t])，忽略幅度）
  突破后未来 N 根内与突破同向的占比 hit_rate
  基准 = 全样本上涨占比（做多）/ 下跌占比（做空）
  事件合约 payout 0.82 → 平衡线 1/(1+0.82)=54.95%

判定：hit_rate 显著 > 基准 且 > 55% 才值得往下做；否则这条线关闭。

env: SYMBOL=BTCUSDT  MIN=10  NS=80,40,20  NHS=6,12,18  YEARS=2023,2024,2025,2026
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import polars as pl

ROOT = "/tmp/bn_bt" if os.path.exists("/tmp/bn_bt") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from morph.kd_trendline import sma_cn, pivots, line_cross, fetch, resample  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
MIN = int(os.environ.get("MIN", "10"))
NS = [int(x) for x in os.environ.get("NS", "80,40,20").split(",")]
NHS = [int(x) for x in os.environ.get("NHS", "6,12,18").split(",")]
YEARS = [int(x) for x in os.environ.get("YEARS", "2023,2024,2025,2026").split(",")]
SK, SD, PIV_K = 2, 2, 3
PAYOUT = 0.82
BREAKEVEN = 1 / (1 + PAYOUT)


def log(m: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def stoch_n(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int):
    hh = pl.Series(h).rolling_max(n).to_numpy()
    ll = pl.Series(l).rolling_min(n).to_numpy()
    k = sma_cn((c - ll) / np.clip(hh - ll, 1e-12, None) * 100, SK)
    d = sma_cn(k, SD)
    return k, d


def analyse(df: pl.DataFrame, n: int, nhs: list[int]) -> None:
    c = df["close"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    ct = df["ct"].to_numpy()
    m = len(c)
    sign = np.r_[np.nan, (np.diff(c) > 0).astype(np.int8)]   # sign[t]=1 if bar t 涨（c[t]>c[t-1]）
    base_up = float(np.nanmean(sign))

    K, D = stoch_n(h, l, c, n)
    ph_t, ph_v = pivots(K, PIV_K, "high")
    pl_t, pl_v = pivots(K, PIV_K, "low")
    up, dn, slope, _ = line_cross(K, ph_t, ph_v, PIV_K)   # 上破峰线做多
    dnx, dnx_dn, _, _ = line_cross(K, pl_t, pl_v, PIV_K)  # 下破谷线做空

    log(f"\n{'=' * 80}")
    log(f"[Stoch({n},{SK},{SD})] bars={m:,} base_up={base_up * 100:.2f}% "
        f"平衡线={BREAKEVEN * 100:.2f}% | 上破={int(up.sum())} 下破={int(dnx_dn.sum())}")

    for nh in nhs:
        for name, mask, want in (("上破做多", up, 1), ("下破做空", dnx_dn, 0)):
            idx = np.where(mask)[0]
            idx = idx[idx + nh < m - 1]
            if len(idx) < 30:
                continue
            hit = np.array([float(np.nanmean(sign[i + 1:i + 1 + nh] == want)) for i in idx])
            avg = float(hit.mean())
            se = float(hit.std(ddof=1) / np.sqrt(len(hit)))
            base = base_up if want == 1 else 1 - base_up
            # 逐月稳定性
            yr = pl.Series(ct[idx]).cast(pl.Datetime("ms")).dt.year().to_numpy()
            byyr = " ".join(f"{y}:{float(hit[yr == y].mean()) * 100:.1f}%" for y in sorted(set(yr))
                            if (yr == y).sum() >= 20)
            flag = "YES" if (avg > BREAKEVEN and avg - 2 * se > base) else "no"
            log(f"  N={nh:2d} {name}: n={len(idx):5d} hit={avg * 100:6.2f}% "
                f"±{se * 100:.2f}pp  基准={base * 100:5.2f}%  "
                f"超基准={(avg - base) * 100:+.2f}pp  edge={flag}  {byyr}")


def main():
    cache = "/tmp/kdtrend"
    os.makedirs(cache, exist_ok=True)
    frames = []
    for y in YEARS:
        name = f"{SYMBOL}_1m_klines_{y}.parquet"
        p = os.path.join(cache, name)
        if not os.path.exists(p) or os.path.getsize(p) < 1e6:
            log(f"下载 {name}")
            p = fetch(name)
        frames.append(pl.read_parquet(p).select("close_time", "high", "low", "close"))
    raw = pl.concat(frames).sort("close_time").unique(subset=["close_time"], keep="last")
    log(f"原始 {raw.height:,} 行")
    bars = resample(raw, MIN)
    log(f"{MIN}m bar {bars.height:,} 行 | {len(NS)} 组 stoch 周期")

    for n in NS:
        analyse(bars, n, NHS)

    log("\nDONE")


if __name__ == "__main__":
    main()
