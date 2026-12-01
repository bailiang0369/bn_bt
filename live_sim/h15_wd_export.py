#!/usr/bin/env python3
"""h15 工作日 paper 实盘用的模型导出（独立新文件，不改动任何现役/旧阶段文件）。

训练口径与 §47.18 v3（h15_wd_live_sim）完全一致：kl.build + h10_signal.add_flow
49 列、工作日过滤、WIN_DAYS=2400、es 5% / thr 10%、5 seeds × 2000 轮、
全局阈值 quantile(|p-.5|, 1-TPD/1440)。

导出内容（/kaggle/working/h15wd_paper_models）：
  - models/m{i}.txt：5 个 LightGBM booster（save_model 文本格式）
  - meta.json：thr / feats / seeds / horizon / month_start_ms / trained_until_ms /
    valid_until_ms（runner 过了月底必须换新模型，禁止跨月复用）

 EXPORT_MONTH 默认取数据最后一个月的**下一个月**（即 walk-forward 的下一个 te 月），
与 live_sim 若跑该月所用的模型/阈值逐位同源。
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

# 与 h15_wd_live_sim 相同的对齐补丁：flow 特征用现役 49 列版本
base.add_flow = _hs.add_flow

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

base.HORIZON = 15
base.WIN_DAYS = 2400
base.ROUNDS = 2000
base.SEEDS = [42, 43, 44, 45, 46]
base.ES_FRAC = 0.05
base.THR_FRAC = 0.10
base.TPD = 6.0
base.BARS_PER_DAY = 1440
base.PAYOUT = 0.838
base.THR_MODE = "global"
base.SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
kl = base.kl
kl.SYMBOL, kl.KLINE_FROM = base.SYMBOL, int(os.environ.get("KLINE_FROM", "2020"))
import morph.two_legs as _tl  # noqa: E402
_tl.ROUNDS = base.ROUNDS

EXPORT_MONTH = os.environ.get("EXPORT_MONTH", "")  # 空 = 自动取数据下一个月
OUT = Path(os.environ.get("EXPORT_OUT", "/kaggle/working/h15wd_paper_models"))


def log(msg: str) -> None:
    print(f"[{time.time() - base.T0:7.1f}s] {msg}", flush=True)


def next_month_start(ym: str) -> tuple[int, str]:
    """给定 'YYYY-MM'，返回下一个月 1 日 0 点的 ms 与 'YYYY-MM'。"""
    y, mo = int(ym[:4]), int(ym[5:7])
    ny, nm = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return (int(dt.datetime(ny, nm, 1, tzinfo=dt.timezone.utc).timestamp() * 1000),
            f"{ny}-{nm:02d}")


def main() -> None:
    raw = kl.load_raw()
    log("原始 K 线加载完成，开始构造特征")
    raw_feat, _ = base.features(raw)
    raw_feat = raw_feat.filter(
        pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday() <= 5)
    log(f"工作日过滤后 {raw_feat.height:,} 行")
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
    if tr_all.height < 100_000:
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
        month=month, month_start_ms=ms, valid_until_ms=valid_until,
        thr=thr, feats=feats, seeds=base.SEEDS, rounds=base.ROUNDS,
        horizon=base.HORIZON, win_days=base.WIN_DAYS, tpd=base.TPD,
        bars_per_day=base.BARS_PER_DAY, payout=base.PAYOUT, thr_mode="global",
        workday_only=True, es_frac=base.ES_FRAC, thr_frac=base.THR_FRAC,
        trained_until_ms=trained_until,
        caliber="kl.build + h10_signal.add_flow (49col) | workday | global thr",
        thr_window_hit_n=int(hit.sum()), thr_window_win=th_win,
    )
    (OUT / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"meta.json / 5 个模型已写入 {OUT}")
    print("DONE")


if __name__ == "__main__":
    main()
