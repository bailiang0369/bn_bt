#!/usr/bin/env python3
"""把 notebook 的工作日触发机制迁移到 1m bar 的 H5/H10/H15。

核心迁移（来自 事件合约test.ipynb）：
  - 只做工作日：build_v0_dataset 内 dow<=5 过滤（训练/验证/测试全程）；
  - 分时段相对阈值：thresh_mode='session_sym'，val 上按亚/欧/美盘各取 top_pct 置信度分位；
  - 宽特征：73 列 BTC_V16_ORDER（Stoch(80,2,2) 拐点 + Anchor + 期现量比/基差）；
  - 全历史训练 + 3 seed LGBM + 逐月 walk-forward（purge=horizon bars）。

与 notebook 唯一不同：horizon 从 30/60 分钟改为 5/10/15 分钟，bar 固定 1m。

env: HORIZONS=5,10,15；TOP_PCTS=1.0,2.0（可多档）；SEEDS=42,101,202；
     START_MONTH=2025-07；END_MONTH=2026-11；PAYOUT=0.85；SMOKE=1 快速验证。
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
T0 = time.time()

SMOKE = os.environ.get("SMOKE", "0") == "1"
HORIZONS = [int(x) for x in os.environ.get("HORIZONS", "5,10,15").split(",") if x.strip()]
TOP_PCTS = [float(x) for x in os.environ.get("TOP_PCTS", "1.0,2.0").split(",") if x.strip()]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,101,202").split(",") if s.strip()]
START_MONTH = os.environ.get("START_MONTH", "2025-07")
END_MONTH = os.environ.get("END_MONTH", "2026-11")
PAYOUT = float(os.environ.get("PAYOUT", "0.85"))


def log(msg: str):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _load_core():
    nb = json.loads((ROOT / "事件合约test.ipynb").read_text(encoding="utf-8"))
    chunks = []
    for idx in (1, 3, 4, 5):
        src = "".join(nb["cells"][idx]["source"])
        src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("!"))
        chunks.append(src)
    ns = {"__name__": "wd_short_core", "__file__": str(ROOT / "事件合约test.ipynb")}
    exec("\n\n".join(chunks), ns)
    log("notebook cell 1/3/4/5 载入完成")
    return ns


def _make_ensure_parquet(ns):
    from morph import ob_kline as ok

    def ensure_parquet(token: str, force_rebuild: bool = False):
        cache = Path(os.environ.get("CACHE_DIR", "/tmp/bn_hisdata_cache"))
        cache.mkdir(parents=True, exist_ok=True)
        out = cache / f"{token}.parquet"
        if out.exists() and not force_rebuild:
            return str(out)
        assets = ok._assets(ok.KLINE_TAG)
        have = sorted(n for n in assets if token in n and n.endswith(".parquet"))
        if not have:
            raise SystemExit(f"{ok.KLINE_TAG} 里没有 {token} 的 1m K 线")
        frames = [pl.read_parquet(ok.fetch(ok.KLINE_TAG, n)) for n in have]
        df = pl.concat(frames, how="vertical_relaxed")
        cols = {"close_time", "open", "high", "low", "close", "um_buy_vol", "um_sell_vol",
                "um_count", "spot_close", "spot_buy_vol", "spot_sell_vol", "spot_count"}
        missing = cols - set(df.columns)
        if missing:
            raise SystemExit(f"{token} 源数据缺列: {sorted(missing)}")
        df = df.unique(subset=["close_time"], keep="last").sort("close_time")
        df.select(sorted(cols)).write_parquet(str(out))
        return str(out)

    ns["ensure_parquet"] = ensure_parquet


def _inject_configs(ns):
    """注入 H5/H10/H15 × top_pct 的工作日配置到 notebook 的 V0_CONFIGS。"""
    base = dict(
        bar_minutes=1, stoch_k_period=80,
        feature_cols=ns["BTC_V16_ORDER"], use_anchor=True,
        deadzone_q=0.0, thresh_mode="session_sym",
        use_catboost_and=False, use_vol_gate=False,
        num_leaves=47, min_child_samples=200, seeds=SEEDS,
    )
    for h in HORIZONS:
        for tp in TOP_PCTS:
            tag = f"H{h}wd_tp{tp:g}"
            ns["V0_CONFIGS"][(tag, "BTC")] = dict(base, horizon_minutes=h, top_pct=tp)


def _daily_stats(sdf, cd, cooldown_fn):
    if sdf.height == 0:
        return dict(days=0)
    sub = sdf[cooldown_fn(sdf["dt"].to_numpy(), cd)]
    daily = sub.group_by(pl.col("dt").dt.date().alias("day")).agg(pl.len().alias("n"))
    n = daily["n"].to_numpy()
    return dict(days=len(n), total=int(n.sum()), mean=round(float(n.mean()), 2),
                median=float(np.median(n)), p10=float(np.percentile(n, 10)),
                p90=float(np.percentile(n, 90)), zero_days=int((n == 0).sum()),
                max=int(n.max()))


def main():
    global START_MONTH
    if SMOKE:
        # 只跑 H10 单档、3 个月、1 seed，验证链路
        HORIZONS[:] = [10]
        TOP_PCTS[:] = [1.0]
        SEEDS[:] = [42]
        START_MONTH = "2026-09"
        log("SMOKE: H10 tp1.0, 2026-09~, 1 seed")

    ns = _load_core()
    _make_ensure_parquet(ns)
    _inject_configs(ns)
    ns["PAYOUT"] = PAYOUT
    ns["BREAKEVEN_WR"] = 1.0 / (1.0 + PAYOUT)

    path = ns["ensure_parquet"]("BTC")
    results = {}
    for h in HORIZONS:
        for tp in TOP_PCTS:
            tag = f"H{h}wd_tp{tp:g}"
            sdf, n_days = ns["run_v0_backtest"](tag, "BTC", path, test_start=START_MONTH)
            results[(h, tp)] = (sdf, n_days)
            sdf.write_parquet(str(WORK / f"wd_short_{tag}.parquet"))
            log(f"落盘 {tag}: {sdf.height} 单 / {n_days} 工作日")
            gc.collect()

    # 汇总：每个配置给出 cd=10/30 两档（短周期用 10m 冷却更贴近实盘槽位）
    rows = []
    monthly = []
    for (h, tp), (sdf, n_days) in results.items():
        for cd in (10, 30):
            r = ns["summarize_df"](f"H{h} tp{tp:g}", "BTC", sdf, n_days, cd)
            r["EV@0.85"] = round(r["胜率%"] / 100 * PAYOUT - (1 - r["胜率%"] / 100), 4)
            rows.append(r)
        sub = sdf[ns["apply_time_cooldown"](sdf["dt"].to_numpy(), 30)]
        for key, g in sub.group_by("ym", maintain_order=True):
            ym = key[0] if isinstance(key, tuple) else key
            w = float(g["win"].mean())
            monthly.append(dict(tag=f"H{h}tp{tp:g}", ym=ym, n=g.height,
                                wr=round(w * 100, 2), ev=round(w * PAYOUT - (1 - w), 4)))

    summary = pl.DataFrame(rows)
    log("=" * 90)
    log("H5/H10/H15 工作日分时段相对阈值汇总（BTC，1m bar）")
    with pl.Config(tbl_rows=40, tbl_cols=16, tbl_width_chars=240):
        print(summary)
    summary.write_csv(str(WORK / "wd_short_summary.csv"))

    mdf = pl.DataFrame(monthly)
    mdf.write_csv(str(WORK / "wd_short_monthly.csv"))
    oos = mdf.filter(pl.col("ym") == END_MONTH)
    log("=" * 90)
    log(f"样本外单月 {END_MONTH}")
    print(oos)

    log("=" * 90)
    log("按天单量分布（cd=30m）")
    for (h, tp), (sdf, _) in results.items():
        log(f"  H{h} tp{tp:g}: {_daily_stats(sdf, 30, ns['apply_time_cooldown'])}")

    log(f"完成，耗时 {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
