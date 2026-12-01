#!/usr/bin/env python3
"""h15 工作日专模逐 bar 实盘模拟（独立新文件，不改动任何现役/旧阶段文件）。

复用 `live_sim/h10_live_sim.py` 的全部函数（features / build_reference / simulate /
check_causal / roll_worst 等），唯一差别：在特征构造后过滤掉周末，只在工作日
训练/验证/测试——对齐篇八 §47.12 已 STRIDE=1 确认的 h15 工作日专模口径
（63.65%@5.7单、月 min 55.56%、0/11 破线、EV@0.838 +0.170）。

环境覆盖（与确认实验一致）：
  HORIZON=15 WIN_DAYS=2400 ROUNDS=2000 SEEDS=42,43,44,45,46
  ES_FRAC=0.05 THR_FRAC=0.10 TPD=6 BARS_PER_DAY=1440 PAYOUT=0.838
  START_MONTH=2026-01 END_MONTH=2026-11
  模拟参数：OFFSET_MIN=0 SLOTS=10 DEDUP=none COOLDOWN_MIN=15 PERTURB_N=12
"""
from __future__ import annotations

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

# 对齐 §47.12 确认口径：h10_live_sim 自带的 add_flow 是旧版（有 lg_flow_spot15/60、
# 缺 lg_flow_divstd15/60），这里换成 h10_signal 现役版本，保证与确认实验同一 49 列特征。
base.add_flow = _hs.add_flow

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# 覆盖为 h15 工作日确认口径（BASE 模块在 import 时已读 env，这里直接改模块变量）
base.HORIZON = 15
base.WIN_DAYS = 2400
base.ROUNDS = 2000
base.SEEDS = [42, 43, 44, 45, 46]
base.ES_FRAC = 0.05
base.THR_FRAC = 0.10
base.TPD = 6.0
base.BARS_PER_DAY = 1440
base.PAYOUT = 0.838
base.START_MONTH = "2026-01"
base.END_MONTH = "2026-11"
base.SLOTS = int(os.environ.get("SLOTS", "10"))
base.COOLDOWN_MIN = 15
base.THR_MODE = "global"  # 工作日专模用单一因果阈值，不做星期阈值
base.PERTURB_N = 12
base.WORK = Path(os.environ.get("LIVE_SIM_OUT", "/kaggle/working/live_sim_h15wd"))
import morph.two_legs as _tl  # noqa: E402
_tl.ROUNDS = base.ROUNDS


def log(msg: str) -> None:
    print(f"[{time.time() - base.T0:7.1f}s] {msg}", flush=True)


def main() -> None:
    os.makedirs(base.WORK / "models", exist_ok=True)
    raw = base.kl.load_raw()
    log("原始 K 线加载完成，开始构造特征")
    raw_feat, _ = base.features(raw)
    # 唯一新增逻辑：只保留 UTC 周一~周五（Polars weekday: 1=Mon … 7=Sun）
    raw_feat = raw_feat.filter(
        pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday() <= 5)
    log(f"工作日过滤后 {raw_feat.height:,} 行")
    raw_feat = base.add_target(raw_feat, base.HORIZON).filter(
        pl.col("target").is_not_null() & pl.col("close").is_not_null()).sort("close_time")
    raw_feat = raw_feat.with_columns(pl.col("close_time").cast(pl.Datetime("ms"))
                                     .dt.strftime("%Y-%m").alias("ym"))
    refs = base.build_reference(raw_feat)
    if not refs:
        raise SystemExit("无可用月份")
    store = dict(events=[], wins=[], months=[])
    causal = []
    for item in refs:
        m = item["meta"]["ym"]
        sim = base.simulate(item, "global")
        st = store
        st["months"].append(dict(ym=m, batch_n=sim["raw_n"], batch_win=sim["raw_win"],
                                 replay_n=sim["n"], replay_win=sim["win"], ev=sim["ev"],
                                 day_mean=sim["day_mean"], day_std=sim["day_std"],
                                 day_min=sim["day_min"], day_max=sim["day_max"],
                                 reject=sim["reasons"], roll_min=sim["roll_min"],
                                 by_wd=sim["by_wd"]))
        st["events"].extend(dict(ym=m, **e) for e in sim["events"])
        st["wins"].extend(sim["wins"])
        log(f"[{m}] batch {sim['raw_n']}单/{sim['raw_win'] * 100:.2f}% → "
            f"replay {sim['n']}单/{sim['win'] * 100:.2f}% EV={sim['ev']:+.3f} "
            f"日单量={sim['day_mean']:.1f}±{sim['day_std']:.1f} 拒单={sim['reasons']}")
        if base.PERTURB_N:
            cs = base.check_causal(base.kl.load_raw(), item)
            causal.extend(dict(ym=m, **c) for c in cs)
            bad = [c for c in cs if c["feat_diff"] > 1e-9 or c["pred_diff"] > 1e-9]
            log(f"[{m}] 未来扰动 {len(cs) - len(bad)}/{len(cs)} 通过")
        pl.DataFrame({"close_time": item["ct"], "target": item["y"], "p": item["p"]}) \
            .write_parquet(base.WORK / f"pred_{m}.parquet")

    w = np.array(store["wins"], dtype=np.int8)
    win = float(w.mean()) if len(w) else float("nan")
    report = dict(
        config=dict(horizon=base.HORIZON, win_days=base.WIN_DAYS, tpd=base.TPD,
                    payout=base.PAYOUT, slots=base.SLOTS, cooldown_min=base.COOLDOWN_MIN,
                    offset_min=base.OFFSET_MIN, dedup=base.DEDUP, workday_only=True,
                    seeds=base.SEEDS, rounds=base.ROUNDS),
        months=store["months"],
        total=dict(batch_n=sum(x["batch_n"] for x in store["months"]), replay_n=len(w),
                   win=win, ev=base.PAYOUT * win - (1 - win) if len(w) else None,
                   month_min=min(x["replay_win"] for x in store["months"]),
                   roll_min=float(base.roll_worst(w)[0]) if len(w) else None,
                   daily_mean=float(np.mean([x["day_mean"] for x in store["months"]])),
                   daily_std=float(np.mean([x["day_std"] for x in store["months"]]))),
        causal=causal,
    )
    import json
    (base.WORK / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pl.DataFrame(store["events"]).write_parquet(base.WORK / "events.parquet")
    print("\n" + "=" * 72)
    print(f"[h15_wd_live_sim] config={report['config']}")
    tt = report["total"]
    print(f"批量命中 {tt['batch_n']} → 可下 {tt['replay_n']}，胜率 {tt['win'] * 100:.2f}%，"
          f"EV={tt['ev']:+.3f}，最差月 {tt['month_min'] * 100:.2f}%，"
          f"日单量 {tt['daily_mean']:.1f}±{tt['daily_std']:.1f}")
    print(f"产物目录 {base.WORK}")
    print("=" * 72)


if __name__ == "__main__":
    main()
