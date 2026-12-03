#!/usr/bin/env python3
"""因果诊断：h15wd/h30wd 的「看涨信号在强下跌趋势中是否更差」。

问题来源：2026-12-03 13:00~17:43 BTC -10.6%，h15wd/h30wd 全程发看涨，paper 17 单 16 负。
要回答：这是结构性问题（趋势状态应作为下单闸门），还是单日噪声？

方法（严格因果）：
  1) 现役 49 列特征（kl.build + h10_signal.add_flow）+ 已发布 5-seed 模型对
     2020 ~ 2026-11 全量 1m bar 推理，得逐 bar p；
  2) 按现役阈值 |p-.5| >= thr 取触发单，分 dir=1 看涨 / dir=0 看跌；
  3) 按因果趋势状态 lg_maslope1440（1日均线斜率）、lg_madev1440（均线偏离）分 5 档分位桶，
     统计各桶 win / EV(payout*win-(1-win)) / n / SE；
  4) 额外按「lg_madev1440 负值持续时长」分组，看长下跌中做多是否更差；
  5) 2026-12-03 当天单独核验。

局限（必须在解读时考虑）：
  - 模型是 2026-11 用截至 11-27 的数据训练的，对 1~11 月是 in-sample，绝对胜率偏高；
    但「强下跌桶 vs 其余桶」的相对差异是同口径对比，方向性结论有效。
  - 若强下跌桶样本很少，SE 会很大，结论只能判「证据不足」而非「无差异」。

env: MODELS=... （默认同时跑 h15wd,h30wd）
"""
from __future__ import annotations

import datetime as dt
import json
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
import lightgbm as lgb                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

T0 = time.time()
PAYOUT = {"h15wd": 0.838, "h30wd": 0.853}


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def stat_block(name: str, labels: np.ndarray, s: np.ndarray, y: np.ndarray,
               payout: float, min_n: int = 30) -> None:
    """按 labels 分组打印 n / win / EV / SE。"""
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


def run_cfg(cfg: str) -> None:
    mdir = ROOT / "paper_models" / cfg
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    feats = meta["feats"]
    thr = float(meta["thr"])
    horizon = int(meta["horizon"])
    boosters = [lgb.Booster(model_file=str(mdir / "models" / f"m{i}.txt"))
                for i in range(len(meta["seeds"]))]
    log(f"[{cfg}] 模型载入 {len(boosters)} seeds, thr={thr:.5f}, horizon={horizon}")

    raw = kl.load_raw()
    df, _ = kl.build(raw)
    df, _ = hs.add_flow(df, feats)
    df = tl.add_target(df, horizon)
    wd = pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday()
    if meta.get("days_mode") == "workday":
        df = df.filter(wd <= 5)
    df = df.filter(pl.col("target").is_not_null() & pl.col("close").is_not_null()).sort("close_time")
    log(f"[{cfg}] 特征构造完成 n={df.height:,}")

    keep = ["close_time", "target", "lg_maslope1440", "lg_madev1440",
            "lg_maslope240", "lg_madev240"]
    ctx = df.select(keep).to_numpy()

    # 全量推理（内存：约 2.5M 行 × 49 列 float32 ≈ 500MB，Kaggle 13GB 足够）
    x = df.select([pl.col(c).cast(pl.Float32) for c in feats]).to_numpy()
    p = np.zeros(len(df), dtype=np.float64)
    for b in boosters:
        p += b.predict(x, num_iteration=None) / len(boosters)
    del x
    log(f"[{cfg}] 推理完成 n={len(p):,}")

    y = df["target"].to_numpy().astype(np.int8)
    s = p - 0.5
    hit = np.abs(s) >= thr
    ct_ms = df["close_time"].to_numpy()

    for d in (1, 0):
        mk = hit & ((s > 0).astype(np.int8) == d)
        if mk.any():
            w = ((s[mk] > 0).astype(np.int8) == y[mk]).astype(np.int8)
            win = float(w.mean())
            print(f"[{cfg}] dir={'看涨' if d else '看跌'} 全样本 n={len(w):6d} "
                  f"win={win * 100:.2f}% EV={PAYOUT[cfg] * win - (1 - win):+.4f}")

    up = hit & (s > 0)
    if not up.any():
        log(f"[{cfg}] 无看涨触发单，跳过分桶")
        return
    su, yu, cu = s[up], y[up], ctx[up]
    ct_u = ct_ms[up]

    i_slope1440 = keep.index("lg_maslope1440")
    i_dev1440 = keep.index("lg_madev1440")

    v = cu[:, i_slope1440].astype(np.float64)
    ok = np.isfinite(v)
    vv = v[ok]
    if len(vv) > 100:
        qs = np.quantile(vv, [0.1, 0.3, 0.5, 0.7, 0.9])
        lab_all = np.full(len(v), -1, dtype=np.int32)
        lab_all[ok] = np.digitize(vv, qs)
        stat_block(f"{cfg} 看涨单 by lg_maslope1440 分位 (0=最负=最强下跌)",
                   lab_all, su, yu, PAYOUT[cfg])

    v = cu[:, i_dev1440].astype(np.float64)
    ok = np.isfinite(v)
    vv = v[ok]
    if len(vv) > 100:
        qs = np.quantile(vv, [0.1, 0.3, 0.5, 0.7, 0.9])
        lab_all = np.full(len(v), -1, dtype=np.int32)
        lab_all[ok] = np.digitize(vv, qs)
        stat_block(f"{cfg} 看涨单 by lg_madev1440 分位 (0=最负=超跌)",
                   lab_all, su, yu, PAYOUT[cfg])

        neg = (v < 0).astype(np.int32)
        run = np.zeros(len(v), dtype=np.int32)
        for j in range(1, len(v)):
            run[j] = run[j - 1] + 1 if neg[j] else 0
        lab = np.digitize(run, [60, 180, 360, 720])
        stat_block(f"{cfg} 看涨单 by 均线下持续时长(60/180/360/720分钟)",
                   lab, su, yu, PAYOUT[cfg])

    day0 = int(dt.datetime(2026, 12, 3, tzinfo=dt.timezone.utc).timestamp() * 1000)
    mk = (ct_u >= day0) & (ct_u < day0 + 86_400_000)
    if mk.any():
        w = np.ones(mk.sum(), dtype=np.int8) == yu[mk]
        print(f"\n[{cfg}] 2026-12-03 当天看涨触发 n={mk.sum():3d} win={w.mean() * 100:.1f}%")


def main() -> None:
    cfgs = [c for c in os.environ.get("MODELS", "h15wd,h30wd").split(",") if c.strip()]
    for cfg in cfgs:
        run_cfg(cfg)
        print("\n" + "=" * 72)
    log("DONE")


if __name__ == "__main__":
    main()
