#!/usr/bin/env python3
"""通用模型导出器（bt_web serv00 runner 用，参数化替代 h15_wd_export.py 单一配置）。

训练口径与各配置的定稿回放完全一致（实验总结 §1 / 详录 §47.12）：
  kl.build + h10_signal.add_flow 49 列、es 5% / thr 10%、5 seeds × 2000 轮、
  全局阈值 quantile(|p-.5|, 1-TPD/BARS_PER_DAY)。

全部参数走环境变量（kaggle_launcher PROJECTS 注入）：
  EXPORT_CFG   配置 id（决定输出目录名，如 h10 / h30wd / eth_h15 / h15_we）
  SYMBOL       BTCUSDT / ETHUSDT
  HORIZON      预测时长（分钟）
  WIN_DAYS     训练窗（h10 基线 1460；h30/h15 系 2400）
  DAYS_MODE    all / workday / weekend
  TPD          目标日均单量（定阈值用）
  PAYOUT       赔付率
  EXPORT_MONTH 空 = 自动取数据下一个月

导出：/kaggle/working/{EXPORT_CFG}/models/m{0..4}.txt + meta.json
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

from live_sim import h10_live_sim as base  # noqa: E402
from morph import h10_signal as _hs  # noqa: E402

base.add_flow = _hs.add_flow  # 现役 49 列 flow 版本

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# ---------- 参数（env 注入） ----------
CFG = os.environ.get("EXPORT_CFG", "h15wd")
base.SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
base.HORIZON = int(os.environ.get("HORIZON", "15"))
base.WIN_DAYS = int(os.environ.get("WIN_DAYS", "2400"))
base.ROUNDS = int(os.environ.get("ROUNDS", "2000"))
base.SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",")]
base.ES_FRAC = float(os.environ.get("ES_FRAC", "0.05"))
base.THR_FRAC = float(os.environ.get("THR_FRAC", "0.10"))
base.TPD = float(os.environ.get("TPD", "6"))
base.BARS_PER_DAY = 1440
base.PAYOUT = float(os.environ.get("PAYOUT", "0.838"))
base.THR_MODE = "global"
DAYS_MODE = os.environ.get("DAYS_MODE", "all")   # all / workday / weekend
kl = base.kl
kl.SYMBOL, kl.KLINE_FROM = base.SYMBOL, int(os.environ.get("KLINE_FROM", "2020"))
import morph.two_legs as _tl  # noqa: E402
_tl.ROUNDS = base.ROUNDS

EXPORT_MONTH = os.environ.get("EXPORT_MONTH", "")
OUT = Path(os.environ.get("EXPORT_OUT", f"/kaggle/working/{CFG}"))
CALIBER = f"kl.build + h10_signal.add_flow (49col) | {DAYS_MODE} | global thr"


def log(msg: str) -> None:
    print(f"[{time.time() - base.T0:7.1f}s] {msg}", flush=True)


def next_month_start(ym: str) -> tuple[int, str]:
    y, mo = int(ym[:4]), int(ym[5:7])
    ny, nm = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return (int(dt.datetime(ny, nm, 1, tzinfo=dt.timezone.utc).timestamp() * 1000),
            f"{ny}-{nm:02d}")


def main() -> None:
    raw = kl.load_raw()
    log("原始 K 线加载完成，开始构造特征")
    raw_feat, _ = base.features(raw)

    wd = pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday()
    if DAYS_MODE == "workday":
        raw_feat = raw_feat.filter(wd <= 5)
    elif DAYS_MODE == "weekend":
        raw_feat = raw_feat.filter(wd >= 6)
    log(f"[{DAYS_MODE}] 过滤后 {raw_feat.height:,} 行")

    raw_feat = base.add_target(raw_feat, base.HORIZON).filter(
        pl.col("target").is_not_null() & pl.col("close").is_not_null()).sort("close_time")
    raw_feat = raw_feat.with_columns(pl.col("close_time").cast(pl.Datetime("ms"))
                                     .dt.strftime("%Y-%m").alias("ym"))

    last_ym = max(raw_feat["ym"].unique().to_list())
    if EXPORT_MONTH:
        y, mo = int(EXPORT_MONTH[:4]), int(EXPORT_MONTH[5:7])
        ms = int(dt.datetime(y, mo, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        month = EXPORT_MONTH
    else:
        ms, month = next_month_start(last_ym)
    log(f"导出目标月 {month}（数据最后月 {last_ym}），月起点 ms={ms}")

    lo = ms - base.WIN_DAYS * base.MS_DAY
    tr_all = raw_feat.filter((pl.col("close_time") < ms) & (pl.col("close_time") >= lo))
    if tr_all.height < 50_000:
        raise SystemExit(f"训练样本不足：{tr_all.height}")
    c1 = int(tr_all.height * (1 - base.ES_FRAC - base.THR_FRAC))
    c2 = int(tr_all.height * (1 - base.THR_FRAC))
    tr, es, th = tr_all[:c1], tr_all[c1:c2], tr_all[c2:]
    feats = [x for x in tr_all.columns if x.startswith("lg_")]
    log(f"特征 {len(feats)} 列 | train {tr.height:,} / es {es.height:,} / thr {th.height:,}")

    xtr = base.matrix(tr, feats)
    ytr = tr["target"].to_numpy().astype(int)
    xes = base.matrix(es, feats)
    yes = es["target"].to_numpy().astype(int)
    xth = base.matrix(th, feats)

    (OUT / "models").mkdir(parents=True, exist_ok=True)
    pth = np.zeros(th.height)
    for i, seed in enumerate(base.SEEDS):
        mdl = base.fit(xtr, ytr, feats, xes, yes, seed=seed)
        mdl.save_model(str(OUT / "models" / f"m{i}.txt"))
        pth += mdl.predict(xth, num_iteration=mdl.best_iteration) / len(base.SEEDS)
        log(f"seed {seed} 训练完成 best_iter={mdl.best_iteration}")

    thr = float(np.quantile(np.abs(pth - .5), 1 - base.TPD / base.BARS_PER_DAY))
    hit = np.abs(pth - .5) >= thr
    yth = th["target"].to_numpy().astype(np.int8)
    th_win = float(((pth[hit] - .5 > 0).astype(np.int8) == yth[hit]).mean()) if hit.any() else float("nan")
    log(f"thr={thr:.5f} | thr 段触发 {int(hit.sum())} 单 / 胜率 {th_win * 100:.2f}%（段内参考）")

    trained_until = int(tr_all["close_time"].max())
    valid_until, _ = next_month_start(month)
    meta = dict(
        cfg=CFG, month=month, month_start_ms=ms, valid_until_ms=valid_until,
        thr=thr, feats=feats, seeds=base.SEEDS, rounds=base.ROUNDS,
        horizon=base.HORIZON, win_days=base.WIN_DAYS, tpd=base.TPD,
        bars_per_day=base.BARS_PER_DAY, payout=base.PAYOUT, thr_mode="global",
        days_mode=DAYS_MODE, symbol=base.SYMBOL,
        es_frac=base.ES_FRAC, thr_frac=base.THR_FRAC,
        trained_until_ms=trained_until, caliber=CALIBER,
        thr_window_hit_n=int(hit.sum()), thr_window_win=th_win,
    )
    (OUT / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"meta.json / {len(base.SEEDS)} 个模型已写入 {OUT}")
    print("DONE")


if __name__ == "__main__":
    main()
