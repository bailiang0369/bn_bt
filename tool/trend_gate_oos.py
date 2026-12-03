#!/usr/bin/env python3
"""OOS 验证：h15wd/h30wd 看涨信号在强下跌趋势中是否更差（严格样本外）。

与 trend_gate_diag.py（in-sample，用已发布模型）不同：
本脚本逐月 walk-forward 重训 5 seed（train 只用当月之前 2400 天），
对当月推理得 p，再按因果趋势特征分桶统计 —— 完全无前视。

口径与现役 h15wdS1/h30wdS1 一致（kaggle_launcher.py:2235-2263）：
  WIN_DAYS=2400, SEEDS=42..46, ROUNDS=2000, ES=5%, THR=10%,
  WORKDAY_ONLY, SESSION_MODE=0（全局 thr）, STRIDE=1,
  TPD=6(h15)/8(h30), PAYOUT=0.838/0.853。
  阈值 thr 用每月 thr 段 |p-.5| 分位定（1 - tpd/1440），只用历史数据。

env: MODELS=h15wd,h30wd; START_MONTH=2026-01; END_MONTH=2026-11
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from morph import kline_long as kl          # noqa: E402
from morph import h10_signal as hs          # noqa: E402
from morph import two_legs as tl            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

T0 = time.time()
CFG_PARAMS = {
    "h15wd": dict(horizon=15, tpd=6, payout=0.838),
    "h30wd": dict(horizon=30, tpd=8, payout=0.853),
}
SEEDS = [42, 43, 44, 45, 46]
WIN_DAYS = 2400
ES_FRAC, THR_FRAC = 0.05, 0.10
BARS_PER_DAY = 1440


def log(m: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def stat_block(name: str, labels: np.ndarray, s: np.ndarray, y: np.ndarray,
               payout: float, min_n: int = 30) -> None:
    print(f"\n  --- {name} ---")
    for lab in np.unique(labels):
        mk = labels == lab
        n = int(mk.sum())
        if n < min_n:
            continue
        w = ((s[mk] > 0).astype(np.int8) == y[mk]).astype(np.int8)
        win = float(w.mean())
        se = float(np.sqrt(win * (1 - win) / max(n / 15, 2)))
        ev = payout * win - (1 - win)
        print(f"    {str(lab):>18}: n={n:6d}  win={win * 100:6.2f}%  "
              f"EV={ev:+.4f}  SE~{se * 100:.2f}pp")


def run_cfg(cfg: str, start_m: str, end_m: str) -> None:
    par = CFG_PARAMS[cfg]
    H, TPD, PAYOUT = par["horizon"], par["tpd"], par["payout"]
    tl.ROUNDS = 2000

    raw = kl.load_raw()
    df, feats = kl.build(raw)
    df, feats = hs.add_flow(df, feats)
    df = tl.add_target(df, H)
    wd = pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday()
    df = df.filter(wd <= 5)   # WORKDAY_ONLY
    df = df.filter(pl.col("target").is_not_null() & pl.col("close").is_not_null()).sort("close_time")
    df = df.with_columns(pl.col("close_time").cast(pl.Datetime("ms")).dt.strftime("%Y-%m").alias("ym"))
    log(f"[{cfg}] 特征 {len(feats)} 列 | {df.height:,} 行 | {df['ym'].min()}~{df['ym'].max()}")

    months = [m for m in sorted(df["ym"].unique().to_list()) if start_m <= m <= end_m]
    keep = ["close_time", "target", "lg_maslope1440", "lg_madev1440"]
    acc_ctx, acc_s, acc_y = [], [], []

    for m in months:
        m_start = int(dt.datetime.strptime(m + "-01", "%Y-%m-%d")
                      .replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
        lo = m_start - WIN_DAYS * 86_400_000
        tr_all = df.filter((pl.col("close_time") < m_start) & (pl.col("close_time") >= lo))
        te = df.filter(pl.col("ym") == m)
        if tr_all.height < 100_000 or te.height < 1000:
            log(f"[{m}] 样本不足跳过")
            continue
        c1 = int(tr_all.height * (1 - ES_FRAC - THR_FRAC))
        c2 = int(tr_all.height * (1 - THR_FRAC))
        tr, es, th = tr_all[:c1], tr_all[c1:c2], tr_all[c2:]
        Xtr, ytr = tl.matrix(tr, feats), tr["target"].to_numpy().astype(int)
        Xes, yes = tl.matrix(es, feats), es["target"].to_numpy().astype(int)
        Xth, Xte = tl.matrix(th, feats), tl.matrix(te, feats)
        pth = np.zeros(th.height)
        pte = np.zeros(te.height)
        for seed in SEEDS:
            mdl = tl.fit(Xtr, ytr, feats, Xes, yes, seed=seed)
            pth += mdl.predict(Xth, num_iteration=mdl.best_iteration) / len(SEEDS)
            pte += mdl.predict(Xte, num_iteration=mdl.best_iteration) / len(SEEDS)
        del Xtr, Xes, Xth, Xte
        thr = float(np.quantile(np.abs(pth - .5), 1 - TPD / BARS_PER_DAY))
        hit = np.abs(pte - .5) >= thr
        up = hit & (pte > .5)
        acc_ctx.append(te.select(keep).to_numpy()[up])
        acc_s.append((pte - .5)[up])
        acc_y.append(te["target"].to_numpy().astype(np.int8)[up])
        log(f"[{m}] thr={thr:.5f} 看涨触发 {int(up.sum())} 单")

    if not acc_s:
        log(f"[{cfg}] 无 OOS 数据")
        return
    ctx = np.concatenate(acc_ctx)
    s = np.concatenate(acc_s)
    y = np.concatenate(acc_y)

    win_all = float((y == 1).mean())
    print(f"\n[{cfg}] OOS 看涨全样本 n={len(y):6d} win={win_all * 100:.2f}% "
          f"EV={PAYOUT * win_all - (1 - win_all):+.4f}")

    v = ctx[:, keep.index("lg_maslope1440")].astype(np.float64)
    ok = np.isfinite(v)
    vv = v[ok]
    qs = np.quantile(vv, [0.1, 0.3, 0.5, 0.7, 0.9])
    lab = np.full(len(v), -1, dtype=np.int32)
    lab[ok] = np.digitize(vv, qs)
    stat_block(f"{cfg} OOS 看涨单 by lg_maslope1440 分位 (0=最负=最强下跌)",
               lab, s, y, PAYOUT)

    v = ctx[:, keep.index("lg_madev1440")].astype(np.float64)
    ok = np.isfinite(v)
    vv = v[ok]
    qs = np.quantile(vv, [0.1, 0.3, 0.5, 0.7, 0.9])
    lab = np.full(len(v), -1, dtype=np.int32)
    lab[ok] = np.digitize(vv, qs)
    stat_block(f"{cfg} OOS 看涨单 by lg_madev1440 分位 (0=最负=超跌)",
               lab, s, y, PAYOUT)

    # 连续下跌时长（按全量 bar 顺序近似，OOS 内累积）
    neg = (ctx[:, keep.index("lg_madev1440")] < 0).astype(np.int32)
    run = np.zeros(len(neg), dtype=np.int32)
    for j in range(1, len(neg)):
        run[j] = run[j - 1] + 1 if neg[j] else 0
    lab = np.digitize(run, [60, 180, 360, 720])
    stat_block(f"{cfg} OOS 看涨单 by 均线下持续时长(60/180/360/720分)", lab, s, y, PAYOUT)


def main() -> None:
    cfgs = [c for c in os.environ.get("MODELS", "h15wd,h30wd").split(",") if c.strip()]
    sm = os.environ.get("START_MONTH", "2026-01")
    em = os.environ.get("END_MONTH", "2026-11")
    for cfg in cfgs:
        run_cfg(cfg, sm, em)
        print("\n" + "=" * 72)
    log("DONE")


if __name__ == "__main__":
    main()
